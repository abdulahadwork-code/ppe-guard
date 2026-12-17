"""Frame annotation (OpenCV, BGR)."""

from __future__ import annotations

import cv2
import numpy as np

from ppe_guard.classes import DISPLAY_NAMES
from ppe_guard.compliance import FrameSummary, Subject
from ppe_guard.detector import Detection

GREEN = (80, 175, 76)
RED = (54, 67, 244)
AMBER = (0, 160, 255)
GREY = (160, 160, 160)
WHITE = (255, 255, 255)
DARK = (30, 30, 30)

STATE_COLORS = {"compliant": GREEN, "violation": RED, "unknown": AMBER}


def _scale(frame: np.ndarray) -> float:
    return max(0.45, min(1.2, frame.shape[0] / 900))


def _label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    th = max(1, int(round(scale * 2)))
    (tw, tht), base = cv2.getTextSize(text, font, scale, th)
    x, y = org
    y = max(y, tht + base + 4)
    x = min(max(0, x), max(0, img.shape[1] - tw - 6))
    cv2.rectangle(img, (x, y - tht - base - 4), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), font, scale, WHITE, th, cv2.LINE_AA)


def draw(frame: np.ndarray, subjects: list[Subject], detections: list[Detection] | None = None,
         summary: FrameSummary | None = None, fps: float | None = None, show_ppe_boxes: bool = True,
         items: list[str] | None = None) -> np.ndarray:
    """items: only draw PPE boxes for these (e.g. the required items); None = all."""
    img = frame.copy()
    s = _scale(img)
    thick = max(2, int(round(3 * s)))

    if show_ppe_boxes and detections:
        for d in detections:
            if d.label.kind not in ("positive", "negative") or (items is not None and d.label.item not in items):
                continue
            color = GREEN if d.label.kind == "positive" else RED
            x1, y1, x2, y2 = map(int, d.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, max(1, thick // 2))
            name = DISPLAY_NAMES.get(d.label.item or "", d.raw_label)
            if d.label.kind == "negative":
                name = f"No {name.lower()}"
            _label(img, f"{name} {d.confidence:.2f}", (x1, y1), color, s * 0.45)

    for subj in subjects:
        color = STATE_COLORS.get(subj.state, GREY)
        x1, y1, x2, y2 = map(int, subj.bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        if subj.state == "violation":
            text = f"{subj.subject_id} | {subj.violation_text().upper()}"
        elif subj.state == "compliant":
            text = f"{subj.subject_id} | OK"
        else:
            text = f"{subj.subject_id} | not judged"
        _label(img, text, (x1, y1 - 2), color, s * 0.55)

    if summary is not None:
        parts = [f"Workers {summary.workers}", f"Compliant {summary.compliant}", f"Violations {summary.violators}"]
        if fps:
            parts.append(f"{fps:.1f} FPS")
        bar = "   ".join(parts)
        h = int(34 * s) + 6
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (img.shape[1], h), DARK, -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
        cv2.putText(img, bar, (10, h - int(10 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s,
                    RED if summary.violators else WHITE, max(1, int(round(2 * s))), cv2.LINE_AA)
    return img
