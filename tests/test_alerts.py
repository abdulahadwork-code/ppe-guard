from ppe_guard.alerts import AlertManager, RateLimiter
from ppe_guard.compliance import MISSING, OK, ItemStatus, Subject


def subject(sid="T1", missing=("helmet",)):
    s = Subject(sid, (0, 0, 10, 100), 0.9)
    for m in missing:
        s.items[m] = ItemStatus(m, MISSING, 0.8)
    s.items.setdefault("vest", ItemStatus("vest", OK, 0.9))
    return s


def test_requires_persistence(clock):
    am = AlertManager(persistence_seconds=1.5, gap_tolerance_seconds=1.0, cooldown_seconds=60, clock=clock)
    assert am.update([subject()]) == []
    clock.advance(1.0)
    assert am.update([subject()]) == []
    clock.advance(0.6)
    out = am.update([subject()])
    assert len(out) == 1 and out[0].new_violations == ["helmet"]


def test_cooldown_suppresses_repeats(clock):
    am = AlertManager(0, 1.0, cooldown_seconds=60, clock=clock)
    assert len(am.update([subject()])) == 1
    for _ in range(50):
        clock.advance(0.5)
        assert am.update([subject()]) == []  # 25s of continuous violation, one alert


def test_fires_again_after_cooldown(clock):
    am = AlertManager(0, 1.0, cooldown_seconds=10, clock=clock)
    assert am.update([subject()])
    clock.advance(5)
    assert am.update([subject()]) == []
    clock.advance(5.1)
    assert am.update([subject()])


def test_gap_resets_persistence(clock):
    am = AlertManager(persistence_seconds=2, gap_tolerance_seconds=0.5, cooldown_seconds=60, clock=clock)
    am.update([subject()])
    clock.advance(1.5)
    am.update([])  # worker compliant / not visible
    clock.advance(1.0)  # gap of 2.5s > tolerance
    assert am.update([subject()]) == []  # timer restarted
    for _ in range(7):  # 1.75s of continuous observation: still below 2s
        clock.advance(0.25)
        assert am.update([subject()]) == []
    clock.advance(0.25)
    assert am.update([subject()])


def test_short_gap_tolerated(clock):
    am = AlertManager(persistence_seconds=2, gap_tolerance_seconds=1.0, cooldown_seconds=60, clock=clock)
    for t, seen in [(0.0, True), (0.4, False), (0.8, True), (1.2, False), (1.6, True)]:
        clock.t = t
        assert am.update([subject()] if seen else []) == []
    clock.t = 2.1
    assert am.update([subject()])  # 2.1s since first seen, every gap < 1s


def test_cooldown_survives_occlusion(clock):
    am = AlertManager(0, gap_tolerance_seconds=0.5, cooldown_seconds=60, clock=clock)
    assert am.update([subject()])
    clock.advance(5)  # long occlusion -> new episode
    assert am.update([subject()]) == []  # but still within cooldown


def test_independent_per_worker_and_item(clock):
    am = AlertManager(0, 1, 60, clock=clock)
    out = am.update([subject("T1", ("helmet", "vest")), subject("T2", ("helmet",))])
    assert {(d.subject.subject_id, tuple(d.new_violations)) for d in out} == {("T1", ("helmet", "vest")), ("T2", ("helmet",))}


def test_immediate_mode(clock):
    am = AlertManager(persistence_seconds=10, clock=clock)
    assert am.update([subject()], immediate=True)


def test_rate_limiter(clock):
    rl = RateLimiter(3, 60, clock=clock)
    assert [rl.allow() for _ in range(4)] == [True, True, True, False]
    clock.advance(61)
    assert rl.allow()
