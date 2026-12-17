"""Per-stream processing: detect -> evaluate compliance -> debounce alerts -> persist/notify -> annotate."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ppe_guard import annotate
from ppe_guard.alerts import AlertManager
from ppe_guard.classes import model_capabilities
from ppe_guard.compliance import ComplianceEngine, FrameSummary, Subject, summarize
from ppe_guard.config import Settings
from ppe_guard.detector import Detection, DetectorProtocol
from ppe_guard.notifiers import NotificationDispatcher
from ppe_guard.storage import Incident, IncidentStore

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    annotated: np.ndarray
    subjects: list[Subject]
    detections: list[Detection]
    summary: FrameSummary
    incidents: list[Incident] = field(default_factory=list)
    inference_ms: float = 0.0
    fps: float = 0.0


class FrameProcessor:
    def __init__(
        self,
        settings: Settings,
        detector: DetectorProtocol,
        store: IncidentStore | None = None,
        dispatcher: NotificationDispatcher | None = None,
        camera: str = "Upload",
        zone: str = "General",
        required_ppe: list[str] | None = None,
        track: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.settings = settings
        self.detector = detector
        self.store = store
        self.dispatcher = dispatcher
        self.camera = camera
        self.zone = zone
        self.track = track
        self.clock = clock
        c = settings.compliance
        self.engine = ComplianceEngine(
            required_ppe or c.required_ppe,
            model_capabilities(detector.info.class_names),
            min_overlap=c.min_overlap,
            missing_is_violation=c.missing_is_violation,
            min_person_height_px=c.min_person_height_px,
        )
        a = settings.alerts
        self.alerts = AlertManager(a.persistence_seconds, a.gap_tolerance_seconds, a.cooldown_seconds, clock=clock)
        self._fps = 0.0
        self._last_t: float | None = None
        self._stats = [0, 0, 0, 0]  # frames, workers, compliant, violators
        self._stats_since = clock()
        self.total_incidents = 0

    @property
    def unsupported_required(self) -> list[str]:
        return self.engine.unsupported_required

    def process(self, frame: np.ndarray, immediate: bool = False, record: bool = True) -> FrameResult:
        """Run the full pipeline on one BGR frame.

        immediate: fire alerts on first sighting (single images / no tracking).
        record:    persist incidents and stats (False for previews).
        """
        t0 = time.perf_counter()
        detections = self.detector.detect(frame, track=self.track)
        inf_ms = (time.perf_counter() - t0) * 1000
        subjects = self.engine.evaluate(detections)
        summary = summarize(subjects)

        now = self.clock()
        if self._last_t is not None:
            dt = max(now - self._last_t, 1e-6)
            self._fps = 1 / dt if self._fps == 0 else 0.9 * self._fps + 0.1 / dt
        self._last_t = now

        annotated = annotate.draw(frame, subjects, detections, summary, fps=self._fps if self.track else None,
                                  items=self.engine.required)

        incidents: list[Incident] = []
        if self.settings.alerts.enabled:
            for dec in self.alerts.update(subjects, immediate=immediate):
                inc = Incident(
                    camera=self.camera,
                    zone=self.zone,
                    subject_id=dec.subject.subject_id,
                    violations=dec.new_violations,
                    confidence=min(
                        (dec.subject.items[v].confidence or dec.subject.confidence) for v in dec.new_violations
                    ),
                )
                if record:
                    self._persist(inc, annotated)
                incidents.append(inc)
        self.total_incidents += len(incidents)

        if record:
            self._accumulate(summary)
        return FrameResult(annotated, subjects, detections, summary, incidents, inf_ms, self._fps)

    def _persist(self, inc: Incident, image: np.ndarray) -> None:
        if self.store is None:
            return
        try:
            if self.settings.alerts.save_snapshots:
                self.store.save_snapshot(inc, image)
            self.store.add_incident(inc)
        except Exception:
            log.exception("Failed to persist incident %s", inc.id)
            return
        if self.dispatcher is not None:
            try:
                self.dispatcher.dispatch(inc)
            except Exception:
                log.exception("Failed to dispatch incident %s", inc.id)

    def _accumulate(self, summary: FrameSummary) -> None:
        s = self._stats
        s[0] += 1
        s[1] += summary.workers - summary.unknown
        s[2] += summary.compliant
        s[3] += summary.violators
        if self.clock() - self._stats_since >= self.settings.streams.stats_flush_seconds:
            self.flush_stats()

    def flush_stats(self) -> None:
        frames, workers, compliant, violators = self._stats
        self._stats = [0, 0, 0, 0]
        self._stats_since = self.clock()
        if self.store is None or frames == 0:
            return
        try:
            self.store.add_frame_stats(self.camera, self.zone, frames, workers, compliant, violators)
        except Exception:
            log.exception("Failed to write frame stats")

    def reset(self) -> None:
        self.flush_stats()
        self.alerts.reset()
        self.detector.reset_tracker()
        self._fps, self._last_t = 0.0, None
