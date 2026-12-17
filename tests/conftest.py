import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ppe_guard.classes import normalize_label  # noqa: E402
from ppe_guard.detector import Detection, ModelInfo  # noqa: E402

PPE_CLASSES = {0: "helmet", 1: "vest", 2: "Person", 3: "no_helmet", 4: "no_vest", 5: "gloves"}


def det(label: str, box, conf: float = 0.9, track_id=None) -> Detection:
    return Detection(tuple(map(float, box)), conf, label, normalize_label(label), track_id)


class FakeDetector:
    """Returns a scripted list of detections per call."""

    def __init__(self, frames: list[list[Detection]], class_names=None):
        self.frames = list(frames)
        self.i = 0
        names = class_names or PPE_CLASSES
        self.info = ModelInfo("fake.pt", names, "cpu", False, {"helmet", "vest", "gloves"}, True)

    def detect(self, frame, track=False):
        out = self.frames[min(self.i, len(self.frames) - 1)] if self.frames else []
        self.i += 1
        return out

    def reset_tracker(self):
        pass


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


@pytest.fixture
def frame():
    return np.zeros((720, 1280, 3), dtype=np.uint8)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def tmp_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("PPE_CONFIG", str(tmp_path / "settings.yaml"))
    from ppe_guard.config import Settings

    return Settings(storage={"data_dir": tmp_path / "data"})
