"""Associate PPE detections with workers and decide per-worker compliance.

Each worker (person box) is split into body regions. A PPE detection is assigned
to the single worker whose matching region covers the largest fraction of the
PPE box, so one hard hat can't satisfy two overlapping workers.

Per required item a worker is:
    ok          - the item was detected on them
    missing     - an explicit "no_<item>" detection, or (when the model can see
                  the item and ``missing_is_violation``) nothing was detected
    unknown     - worker too small to judge, or absence isn't evidence
    unsupported - the loaded model has no classes for this item
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ppe_guard.classes import DISPLAY_NAMES, PPE_ITEMS
from ppe_guard.detector import Detection

OK, MISSING, UNKNOWN, UNSUPPORTED = "ok", "missing", "unknown", "unsupported"

Box = tuple[float, float, float, float]


@dataclass
class ItemStatus:
    item: str
    status: str
    confidence: float | None = None


@dataclass
class Subject:
    subject_id: str
    bbox: Box
    confidence: float
    track_id: int | None = None
    orphan: bool = False  # created from a no_<item> box with no matching person
    evaluable: bool = True
    items: dict[str, ItemStatus] = field(default_factory=dict)

    @property
    def violations(self) -> list[str]:
        return [i for i, s in self.items.items() if s.status == MISSING]

    @property
    def is_compliant(self) -> bool:
        return self.evaluable and not self.violations

    @property
    def state(self) -> str:
        if not self.evaluable:
            return UNKNOWN
        return "violation" if self.violations else "compliant"

    def violation_text(self) -> str:
        return ", ".join(f"No {DISPLAY_NAMES.get(v, v).lower()}" for v in self.violations)


def body_region(person: Box, region: str) -> Box:
    x1, y1, x2, y2 = person
    w, h = x2 - x1, y2 - y1
    pad = 0.1 * w
    if region == "head":
        return (x1 - pad, y1 - 0.15 * h, x2 + pad, y1 + 0.35 * h)
    if region == "face":
        return (x1, y1, x2, y1 + 0.4 * h)
    if region == "torso":
        return (x1 - pad, y1 + 0.15 * h, x2 + pad, y1 + 0.8 * h)
    if region == "feet":
        return (x1 - pad, y1 + 0.65 * h, x2 + pad, y2 + 0.1 * h)
    return (x1 - pad, y1 - 0.1 * h, x2 + pad, y2 + 0.1 * h)


def coverage(item: Box, region: Box) -> float:
    """Fraction of ``item`` that lies inside ``region``."""
    ix1, iy1 = max(item[0], region[0]), max(item[1], region[1])
    ix2, iy2 = min(item[2], region[2]), min(item[3], region[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(0.0, item[2] - item[0]) * max(0.0, item[3] - item[1])
    return inter / area if area > 0 else 0.0


class ComplianceEngine:
    def __init__(
        self,
        required_ppe: list[str],
        capabilities: dict[str, dict[str, bool]],
        min_overlap: float = 0.3,
        missing_is_violation: bool = True,
        min_person_height_px: int = 60,
    ):
        self.required = [i for i in required_ppe if i in PPE_ITEMS]
        self.caps = capabilities
        self.min_overlap = min_overlap
        self.missing_is_violation = missing_is_violation
        self.min_person_height_px = min_person_height_px

    def is_supported(self, item: str) -> bool:
        c = self.caps.get(item, {})
        return bool(c.get("positive") or c.get("negative"))

    @property
    def unsupported_required(self) -> list[str]:
        return [i for i in self.required if not self.is_supported(i)]

    def _absent_status(self, item: str) -> str:
        c = self.caps.get(item, {})
        if not (c.get("positive") or c.get("negative")):
            return UNSUPPORTED
        if not c.get("positive"):
            # Model only flags absence; no "no_item" box => assume worn.
            return OK
        return MISSING if self.missing_is_violation else UNKNOWN

    def evaluate(self, detections: list[Detection]) -> list[Subject]:
        persons = [d for d in detections if d.label.kind == "person"]
        ppe = [d for d in detections if d.label.kind in ("positive", "negative") and d.label.item in PPE_ITEMS]

        assigned: dict[int, list[Detection]] = {i: [] for i in range(len(persons))}
        orphans: list[Detection] = []
        for det in ppe:
            region_name = PPE_ITEMS[det.label.item]  # type: ignore[index]
            best_i, best_score = -1, 0.0
            for i, p in enumerate(persons):
                score = coverage(det.bbox, body_region(p.bbox, region_name))
                if score > best_score:
                    best_i, best_score = i, score
            if best_i >= 0 and best_score >= self.min_overlap:
                assigned[best_i].append(det)
            else:
                orphans.append(det)

        subjects: list[Subject] = []
        # If the model can't see any required item, nobody can be judged (never report "compliant").
        any_supported = any(self.is_supported(i) for i in self.required)
        for i, p in enumerate(persons):
            sid = f"T{p.track_id}" if p.track_id is not None else f"P{i + 1}"
            subj = Subject(sid, p.bbox, p.confidence, track_id=p.track_id)
            subj.evaluable = any_supported and p.height >= self.min_person_height_px
            for item in self.required:
                subj.items[item] = self._item_status(item, assigned[i], subj.evaluable)
            subjects.append(subj)

        # Explicit "no_<item>" boxes we couldn't attach to a person still count.
        n = 0
        for det in orphans:
            if det.label.kind != "negative" or det.label.item not in self.required:
                continue
            n += 1
            sid = f"T{det.track_id}" if det.track_id is not None else f"U{n}"
            subj = Subject(sid, det.bbox, det.confidence, track_id=det.track_id, orphan=True)
            subj.items[det.label.item] = ItemStatus(det.label.item, MISSING, det.confidence)  # type: ignore[index]
            subjects.append(subj)
        return subjects

    def _item_status(self, item: str, dets: list[Detection], evaluable: bool) -> ItemStatus:
        if not self.is_supported(item):
            return ItemStatus(item, UNSUPPORTED)
        if not evaluable:
            return ItemStatus(item, UNKNOWN)
        pos = max((d.confidence for d in dets if d.label.kind == "positive" and d.label.item == item), default=None)
        neg = max((d.confidence for d in dets if d.label.kind == "negative" and d.label.item == item), default=None)
        if neg is not None and (pos is None or neg >= pos):
            return ItemStatus(item, MISSING, neg)
        if pos is not None:
            return ItemStatus(item, OK, pos)
        return ItemStatus(item, self._absent_status(item))


@dataclass
class FrameSummary:
    workers: int
    compliant: int
    violators: int
    unknown: int
    violations_by_item: dict[str, int]

    @property
    def compliance_rate(self) -> float | None:
        judged = self.compliant + self.violators
        return self.compliant / judged if judged else None


def summarize(subjects: list[Subject]) -> FrameSummary:
    by_item: dict[str, int] = {}
    compliant = violators = unknown = 0
    for s in subjects:
        if not s.evaluable:
            unknown += 1
        elif s.violations:
            violators += 1
            for v in s.violations:
                by_item[v] = by_item.get(v, 0) + 1
        else:
            compliant += 1
    return FrameSummary(len(subjects), compliant, violators, unknown, by_item)
