import time

import numpy as np
from conftest import FakeDetector, det

from ppe_guard.config import CameraConfig, Settings, load_settings, save_settings
from ppe_guard.notifiers import NotificationDispatcher
from ppe_guard.pipeline import FrameProcessor
from ppe_guard.storage import Incident, IncidentStore

PERSON = (100, 100, 300, 600)
HELMET = (150, 80, 250, 160)
VEST = (120, 250, 280, 450)


def test_pipeline_end_to_end(tmp_settings, frame, clock):
    store = IncidentStore(tmp_settings.storage.db_path, tmp_settings.storage.snapshot_dir)
    violating = [det("Person", PERSON, track_id=4), det("vest", VEST)]
    detector = FakeDetector([violating])
    proc = FrameProcessor(tmp_settings, detector, store, None, camera="Gate", zone="North", clock=clock)

    incidents = []
    for _ in range(40):  # 4 seconds at 10 FPS
        res = proc.process(frame)
        incidents += res.incidents
        clock.advance(0.1)
    proc.flush_stats()

    assert len(incidents) == 1, "one debounced alert for a persistent violation"
    inc = incidents[0]
    assert inc.subject_id == "T4" and inc.violations == ["helmet"] and inc.camera == "Gate"
    assert res.annotated.shape == frame.shape and not np.array_equal(res.annotated, frame)

    df = store.incidents_df()
    assert len(df) == 1 and df.iloc[0]["zone"] == "North"
    assert df.iloc[0]["snapshot"] and (tmp_settings.storage.snapshot_dir).exists()
    stats = store.stats_df()
    assert stats["frames"].sum() == 40 and stats["violator_obs"].sum() == 40


def test_compliant_stream_raises_nothing(tmp_settings, frame, clock):
    detector = FakeDetector([[det("Person", PERSON, track_id=1), det("helmet", HELMET), det("vest", VEST)]])
    proc = FrameProcessor(tmp_settings, detector, None, None, clock=clock)
    for _ in range(30):
        assert proc.process(frame).incidents == []
        clock.advance(0.1)


def test_store_ack_delete_purge(tmp_path):
    store = IncidentStore(tmp_path / "db.sqlite", tmp_path / "snaps")
    a = Incident("Cam1", "Z", "T1", ["helmet"], 0.9)
    b = Incident("Cam2", "Z", "T2", ["vest", "helmet"], 0.8, ts=time.time() - 40 * 86400)
    store.save_snapshot(a, np.zeros((50, 50, 3), np.uint8))
    store.add_incident(a)
    store.add_incident(b)
    assert store.count_unacknowledged() == 2
    assert store.acknowledge([a.id], by="tester", notes="ok") == 1
    assert store.count_unacknowledged() == 1
    assert len(store.incidents_df(cameras=["Cam1"])) == 1
    assert len(store.incidents_df(acknowledged=True)) == 1
    assert store.purge_older_than(30) == 1
    assert store.cameras() == ["Cam1"]
    store.delete([a.id])
    assert store.incidents_df().empty


def test_settings_roundtrip_without_secrets(tmp_path, monkeypatch):
    path = tmp_path / "s.yaml"
    monkeypatch.setenv("PPE_CONFIG", str(path))
    monkeypatch.setenv("PPE_NOTIFY__SLACK_WEBHOOK_URL", "https://hooks.example/secret")
    s = Settings(site_name="Plant 7", streams={"cameras": [CameraConfig(name="A", source=0, required_ppe=["helmet"])]})
    save_settings(s, path)
    text = path.read_text()
    assert "secret" not in text and "slack_webhook_url" not in text
    loaded = load_settings()
    assert loaded.site_name == "Plant 7"
    assert loaded.streams.cameras[0].source == "0"
    assert loaded.required_ppe_for(loaded.streams.cameras[0]) == ["helmet"]
    assert loaded.notify.slack_webhook_url.get_secret_value() == "https://hooks.example/secret"


def test_env_overrides_yaml(tmp_path, monkeypatch):
    path = tmp_path / "s.yaml"
    path.write_text("model:\n  confidence: 0.2\n")
    monkeypatch.setenv("PPE_CONFIG", str(path))
    assert load_settings().model.confidence == 0.2
    monkeypatch.setenv("PPE_MODEL__CONFIDENCE", "0.6")
    assert load_settings().model.confidence == 0.6


def test_invalid_ppe_rejected():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(compliance={"required_ppe": ["helmet", "jetpack"]})


def test_dispatcher_noop_when_unconfigured(tmp_settings):
    d = NotificationDispatcher(tmp_settings.notify, "Site")
    assert d.active == []
    assert d.dispatch(Incident("C", "Z", "T1", ["helmet"])) is None
    ok, msg = d.test("slack")
    assert not ok and "not enabled" in msg
