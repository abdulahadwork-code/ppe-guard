from conftest import PPE_CLASSES, det

from ppe_guard.classes import model_capabilities
from ppe_guard.compliance import MISSING, OK, UNKNOWN, UNSUPPORTED, ComplianceEngine, coverage, summarize

PERSON = (100, 100, 300, 600)
HELMET = (150, 80, 250, 160)
VEST = (120, 250, 280, 450)


def engine(required=("helmet", "vest"), names=PPE_CLASSES, **kw):
    return ComplianceEngine(list(required), model_capabilities(names), **kw)


def test_coverage():
    assert coverage((0, 0, 10, 10), (0, 0, 20, 20)) == 1.0
    assert coverage((0, 0, 10, 10), (5, 0, 20, 20)) == 0.5
    assert coverage((0, 0, 10, 10), (50, 50, 60, 60)) == 0.0


def test_fully_compliant_worker():
    subs = engine().evaluate([det("Person", PERSON, track_id=1), det("helmet", HELMET), det("vest", VEST)])
    assert len(subs) == 1
    s = subs[0]
    assert s.subject_id == "T1"
    assert s.items["helmet"].status == OK and s.items["vest"].status == OK
    assert s.is_compliant and s.state == "compliant"


def test_missing_item_is_violation_when_model_can_see_it():
    s = engine().evaluate([det("Person", PERSON), det("helmet", HELMET)])[0]
    assert s.violations == ["vest"]
    assert s.state == "violation"


def test_missing_item_not_violation_when_disabled():
    s = engine(missing_is_violation=False).evaluate([det("Person", PERSON), det("helmet", HELMET)])[0]
    assert s.items["vest"].status == UNKNOWN
    assert s.is_compliant


def test_explicit_negative_beats_weaker_positive():
    s = engine().evaluate([det("Person", PERSON), det("helmet", HELMET, 0.4), det("no_helmet", HELMET, 0.8),
                           det("vest", VEST)])[0]
    assert s.items["helmet"].status == MISSING
    assert s.items["helmet"].confidence == 0.8


def test_helmet_held_in_hand_does_not_count():
    hand_helmet = (260, 380, 330, 440)  # beside the hip, outside the head region
    s = engine().evaluate([det("Person", PERSON), det("helmet", hand_helmet), det("vest", VEST)])[0]
    assert s.items["helmet"].status == MISSING


def test_ppe_assigned_to_best_matching_worker_only():
    p1, p2 = (100, 100, 300, 600), (400, 100, 600, 600)
    helmet_p2 = (450, 80, 550, 160)
    subs = engine(required=["helmet"]).evaluate([det("Person", p1), det("Person", p2), det("helmet", helmet_p2)])
    assert subs[0].items["helmet"].status == MISSING
    assert subs[1].items["helmet"].status == OK


def test_small_person_is_not_judged():
    tiny = (10, 10, 30, 50)
    s = engine(min_person_height_px=60).evaluate([det("Person", tiny)])[0]
    assert not s.evaluable and s.state == "unknown" and not s.violations


def test_orphan_negative_creates_subject():
    subs = engine().evaluate([det("no_helmet", (900, 100, 960, 160), 0.7, track_id=9)])
    assert len(subs) == 1 and subs[0].orphan and subs[0].subject_id == "T9"
    assert subs[0].violations == ["helmet"]


def test_unsupported_item_is_ignored():
    s = engine(required=["helmet", "mask"]).evaluate([det("Person", PERSON), det("helmet", HELMET)])[0]
    assert s.items["mask"].status == UNSUPPORTED
    assert s.is_compliant


def test_negative_only_model_assumes_worn_without_evidence():
    names = {0: "person", 1: "head"}  # "head" = bare head => helmet missing
    s = engine(required=["helmet"], names=names).evaluate([det("person", PERSON)])[0]
    assert s.items["helmet"].status == OK
    s = engine(required=["helmet"], names=names).evaluate([det("person", PERSON), det("head", HELMET)])[0]
    assert s.items["helmet"].status == MISSING


def test_summary():
    subs = engine().evaluate([
        det("Person", PERSON), det("helmet", HELMET), det("vest", VEST),
        det("Person", (400, 100, 600, 600)),
        det("Person", (10, 10, 20, 30)),
    ])
    s = summarize(subs)
    assert (s.workers, s.compliant, s.violators, s.unknown) == (3, 1, 1, 1)
    assert s.violations_by_item == {"helmet": 1, "vest": 1}
    assert s.compliance_rate == 0.5
