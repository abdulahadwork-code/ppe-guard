"""YOLO-based object detector with PPE label normalisation and optional tracking."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from ppe_guard.classes import CanonicalLabel, model_capabilities, normalize_label, supported_items
from ppe_guard.config import ModelSettings

log = logging.getLogger(__name__)


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float
    raw_label: str
    label: CanonicalLabel
    track_id: int | None = None

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


@dataclass
class ModelInfo:
    weights: str
    class_names: dict[int, str]
    device: str
    demo_mode: bool
    supported_items: set[str] = field(default_factory=set)
    has_person_class: bool = False


class DetectorProtocol(Protocol):
    info: ModelInfo

    def detect(self, frame: np.ndarray, track: bool = False) -> list[Detection]: ...

    def reset_tracker(self) -> None: ...


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - torch import problems
        pass
    return "cpu"


def _is_official_ultralytics_name(weights: str) -> bool:
    """Names like 'yolo11n.pt' are auto-downloaded from the official Ultralytics release assets."""
    p = Path(weights)
    return p.parent == Path(".") and p.name.startswith(("yolo", "yolov")) and p.suffix == ".pt"


class YoloDetector:
    """Thread-safe wrapper around an Ultralytics YOLO model.

    One instance owns one tracker state. Use a separate instance per video
    stream when tracking; a shared instance is fine for stateless ``predict``.
    """

    def __init__(self, settings: ModelSettings):
        from ultralytics import YOLO  # heavy import, keep lazy

        self.settings = settings
        self._lock = threading.Lock()
        weights, demo = self._pick_weights(settings)
        self.device = resolve_device(settings.device)
        t0 = time.perf_counter()
        self.model = YOLO(weights)
        names = dict(self.model.names) if self.model.names else {}
        caps = model_capabilities(names)
        self.info = ModelInfo(
            weights=weights,
            class_names=names,
            device=self.device,
            demo_mode=demo or not supported_items(names),
            supported_items=supported_items(names),
            has_person_class=caps["person"]["positive"],
        )
        self._label_cache = {i: normalize_label(n) for i, n in names.items()}
        self._warmup()
        log.info(
            "Loaded model %s on %s in %.2fs (classes=%d, ppe=%s, demo=%s)",
            weights, self.device, time.perf_counter() - t0, len(names),
            sorted(self.info.supported_items), self.info.demo_mode,
        )

    @staticmethod
    def _pick_weights(settings: ModelSettings) -> tuple[str, bool]:
        w = settings.weights
        if Path(w).exists() or _is_official_ultralytics_name(w):
            return w, False
        log.warning("PPE weights '%s' not found - falling back to '%s' (demo mode)", w, settings.fallback_weights)
        return settings.fallback_weights, True

    def _warmup(self) -> None:
        """Run one dummy inference + tracker init so the first real frame isn't slow."""
        try:
            dummy = np.zeros((self.settings.imgsz, self.settings.imgsz, 3), dtype=np.uint8)
            self.detect(dummy, track=True)
            self.reset_tracker()
        except Exception as e:  # warm-up is best effort
            log.debug("Warm-up skipped: %s", e)

    def reset_tracker(self) -> None:
        with self._lock:
            predictor = getattr(self.model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                for t in predictor.trackers:
                    t.reset()

    def detect(self, frame: np.ndarray, track: bool = False) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        kwargs = dict(
            conf=self.settings.confidence,
            iou=self.settings.iou,
            imgsz=self.settings.imgsz,
            device=self.device,
            verbose=False,
        )
        if self.settings.half and self.device.startswith("cuda"):
            kwargs["half"] = True
        with self._lock:
            if track:
                results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", **kwargs)
            else:
                results = self.model.predict(frame, **kwargs)
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if (track and boxes.id is not None) else None
        out: list[Detection] = []
        for i in range(len(xyxy)):
            c = int(clss[i])
            out.append(
                Detection(
                    bbox=tuple(float(v) for v in xyxy[i]),  # type: ignore[arg-type]
                    confidence=float(confs[i]),
                    raw_label=self.info.class_names.get(c, str(c)),
                    label=self._label_cache.get(c, CanonicalLabel("other")),
                    track_id=int(ids[i]) if ids is not None else None,
                )
            )
        return out
