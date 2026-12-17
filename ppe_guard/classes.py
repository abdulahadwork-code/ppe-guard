"""Canonical PPE taxonomy and normalisation of arbitrary model class names.

Public PPE datasets use very different label names ("Hardhat", "NO-Hardhat",
"helmet", "no_helmet", "head", "Safety Vest", ...). Everything downstream works
on a small canonical vocabulary so any reasonable PPE model can be dropped in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PERSON = "person"

# Canonical PPE items and the body region each one is expected in.
PPE_ITEMS: dict[str, str] = {
    "helmet": "head",
    "vest": "torso",
    "mask": "face",
    "goggles": "face",
    "gloves": "full",
    "boots": "feet",
}

DISPLAY_NAMES: dict[str, str] = {
    "helmet": "Hard hat",
    "vest": "Hi-vis vest",
    "mask": "Face mask",
    "goggles": "Safety goggles",
    "gloves": "Gloves",
    "boots": "Safety boots",
}

_ALIASES: dict[str, set[str]] = {
    PERSON: {"person", "persons", "people", "worker", "workers", "human", "man", "pedestrian"},
    "helmet": {"helmet", "helmets", "hardhat", "hardhats", "safetyhelmet", "hat", "withhelmet"},
    "vest": {"vest", "vests", "safetyvest", "reflectivevest", "hivis", "hiviz", "jacket", "withvest"},
    "mask": {"mask", "masks", "facemask", "withmask"},
    "goggles": {"goggles", "goggle", "glasses", "safetyglasses", "eyewear"},
    "gloves": {"glove", "gloves", "safetygloves"},
    "boots": {"boots", "boot", "shoes", "shoe", "safetyboots", "safetyshoes"},
}

_NEGATIVE_PREFIXES = ("no", "without", "missing", "not")
# Labels that mean "this item is absent" without a no- prefix.
_NEGATIVE_SPECIAL = {"head": "helmet", "barehead": "helmet"}

_ALIAS_LOOKUP = {alias: canon for canon, aliases in _ALIASES.items() for alias in aliases}


@dataclass(frozen=True)
class CanonicalLabel:
    kind: str  # "person" | "positive" | "negative" | "other"
    item: str | None = None  # canonical PPE item for positive/negative

    @property
    def key(self) -> str:
        if self.kind == "person":
            return PERSON
        if self.kind == "positive":
            return str(self.item)
        if self.kind == "negative":
            return f"no_{self.item}"
        return "other"


def _squash(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def normalize_label(raw: str) -> CanonicalLabel:
    """Map a raw model class name to a canonical label."""
    s = _squash(raw)
    if not s:
        return CanonicalLabel("other")
    if s in _NEGATIVE_SPECIAL:
        return CanonicalLabel("negative", _NEGATIVE_SPECIAL[s])
    canon = _ALIAS_LOOKUP.get(s)
    if canon == PERSON:
        return CanonicalLabel("person")
    if canon:
        return CanonicalLabel("positive", canon)
    for prefix in _NEGATIVE_PREFIXES:
        if s.startswith(prefix) and len(s) > len(prefix):
            rest = s[len(prefix):]
            canon = _ALIAS_LOOKUP.get(rest)
            if canon and canon != PERSON:
                return CanonicalLabel("negative", canon)
    return CanonicalLabel("other")


def model_capabilities(class_names: dict[int, str] | list[str]) -> dict[str, dict[str, bool]]:
    """Which PPE items a model can see positively and/or negatively, plus person support."""
    names = class_names.values() if isinstance(class_names, dict) else class_names
    caps: dict[str, dict[str, bool]] = {item: {"positive": False, "negative": False} for item in PPE_ITEMS}
    caps[PERSON] = {"positive": False, "negative": False}
    for raw in names:
        label = normalize_label(raw)
        if label.kind == "person":
            caps[PERSON]["positive"] = True
        elif label.kind in ("positive", "negative") and label.item:
            caps[label.item][label.kind] = True
    return caps


def supported_items(class_names: dict[int, str] | list[str]) -> set[str]:
    caps = model_capabilities(class_names)
    return {i for i in PPE_ITEMS if caps[i]["positive"] or caps[i]["negative"]}
