import pytest

from ppe_guard.classes import model_capabilities, normalize_label, supported_items


@pytest.mark.parametrize("raw,key", [
    ("Hardhat", "helmet"), ("helmet", "helmet"), ("NO-Hardhat", "no_helmet"), ("no_helmet", "no_helmet"),
    ("head", "no_helmet"), ("Safety Vest", "vest"), ("NO-Safety Vest", "no_vest"), ("no_vest", "no_vest"),
    ("Person", "person"), ("worker", "person"), ("gloves", "gloves"), ("no_gloves", "no_gloves"),
    ("no_goggle", "no_goggles"), ("boots", "boots"), ("no_boots", "no_boots"), ("Mask", "mask"),
    ("NO-Mask", "no_mask"), ("Safety Cone", "other"), ("machinery", "other"), ("none", "other"), ("", "other"),
])
def test_normalize(raw, key):
    assert normalize_label(raw).key == key


def test_capabilities_roboflow_style():
    names = ["Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person", "Safety Cone", "Safety Vest"]
    caps = model_capabilities(names)
    assert caps["helmet"] == {"positive": True, "negative": True}
    assert caps["vest"] == {"positive": True, "negative": True}
    assert caps["person"]["positive"]
    assert supported_items(names) == {"helmet", "vest", "mask"}


def test_coco_model_has_no_ppe():
    assert supported_items({0: "person", 1: "bicycle", 2: "car"}) == set()
