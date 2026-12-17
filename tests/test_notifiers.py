import base64

import numpy as np
import pytest

from ppe_guard import notifiers
from ppe_guard.config import NotifySettings
from ppe_guard.notifiers import NotificationDispatcher
from ppe_guard.storage import Incident, IncidentStore


class Resp:
    def raise_for_status(self):
        pass


@pytest.fixture
def posts(monkeypatch):
    calls = []
    monkeypatch.setattr(notifiers.requests, "post", lambda url, **kw: calls.append((url, kw)) or Resp())
    monkeypatch.setattr(notifiers.time, "sleep", lambda s: None)
    return calls


def test_webhook_and_slack_payloads(tmp_path, posts):
    store = IncidentStore(tmp_path / "db", tmp_path / "snaps")
    inc = Incident("Gate A", "North", "T7", ["helmet", "vest"], 0.88)
    store.save_snapshot(inc, np.zeros((20, 20, 3), np.uint8))
    store.add_incident(inc)
    cfg = NotifySettings(webhook_enabled=True, webhook_url="https://hook.example/x",
                         slack_enabled=True, slack_webhook_url="https://hooks.slack.example/y")
    d = NotificationDispatcher(cfg, "Plant 1", on_sent=store.mark_notified)
    sent = d.dispatch(inc).result(timeout=5)
    assert sorted(sent) == ["slack", "webhook"]
    by_url = {u: kw["json"] for u, kw in posts}
    hook = by_url["https://hook.example/x"]
    assert hook["event"] == "ppe_violation" and hook["violations"] == ["helmet", "vest"] and hook["site"] == "Plant 1"
    assert base64.b64decode(hook["snapshot_jpeg_base64"])[:2] == b"\xff\xd8"  # JPEG
    assert "Hard hat" in by_url["https://hooks.slack.example/y"]["text"]
    assert store.incidents_df().iloc[0]["notified"] in ("slack,webhook", "webhook,slack")


def test_retries_then_gives_up(monkeypatch):
    attempts = []

    def boom(url, **kw):
        attempts.append(url)
        raise ConnectionError("down")

    monkeypatch.setattr(notifiers.requests, "post", boom)
    monkeypatch.setattr(notifiers.time, "sleep", lambda s: None)
    cfg = NotifySettings(webhook_enabled=True, webhook_url="https://hook.example/x", max_retries=3)
    d = NotificationDispatcher(cfg, "Plant 1")
    assert d.dispatch(Incident("C", "Z", "T1", ["helmet"])).result(timeout=5) == []
    assert len(attempts) == 3


def test_rate_limit_drops_excess(posts):
    cfg = NotifySettings(webhook_enabled=True, webhook_url="https://hook.example/x")
    d = NotificationDispatcher(cfg, "S", max_per_minute=2)
    futures = [d.dispatch(Incident("C", "Z", f"T{i}", ["helmet"])) for i in range(4)]
    assert [f is not None for f in futures] == [True, True, False, False]
