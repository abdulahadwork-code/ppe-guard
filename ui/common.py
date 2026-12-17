from __future__ import annotations
import io
import json
import time
import wave
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ppe_guard.classes import DISPLAY_NAMES
from ppe_guard.config import Settings, load_settings
from ppe_guard.detector import YoloDetector
from ppe_guard.notifiers import NotificationDispatcher
from ppe_guard.services import build_dispatcher, build_store, setup_logging
from ppe_guard.storage import IncidentStore

PALETTE = {"ok": "#16a34a", "bad": "#dc2626", "warn": "#f59e0b", "muted": "#64748b"}
def settings() -> Settings:
    """Settings for this script run (re-read each run so Settings-page edits apply immediately)."""
    if "_settings" not in st.session_state or st.session_state.get("_settings_dirty"):
        st.session_state["_settings"] = load_settings()
        st.session_state["_settings_dirty"] = False
    s = st.session_state["_settings"]
    setup_logging(s)
    return s


def invalidate_settings() -> None:
    st.session_state["_settings_dirty"] = True
    _store.clear()
    _dispatcher.clear()
    for k in [k for k in st.session_state if k.startswith("_det_")]:
        del st.session_state[k]


@st.cache_resource(show_spinner=False)
def _store(db: str, snaps: str) -> IncidentStore:
    return IncidentStore(Path(db), Path(snaps))


def store() -> IncidentStore:
    s = settings()
    return _store(str(s.storage.db_path), str(s.storage.snapshot_dir))


@st.cache_resource(show_spinner=False)
def _dispatcher(key: str, _settings: Settings, _store_obj: IncidentStore) -> NotificationDispatcher:
    return build_dispatcher(_settings, _store_obj)


def dispatcher() -> NotificationDispatcher:
    s = settings()
    key = s.notify.model_dump_json() + s.site_name + str(s.alerts.max_alerts_per_minute)
    # SecretStr dumps as '**********', so include a hash of the real secrets in the cache key.
    secrets = "|".join(v.get_secret_value() for v in (s.notify.smtp_password, s.notify.slack_webhook_url,
                                                       s.notify.webhook_url, s.notify.telegram_bot_token))
    key += str(hash(secrets))
    return _dispatcher(key, s, store())


@st.cache_resource(show_spinner="Loading detection model...")
def _shared_detector(model_json: str) -> YoloDetector:
    from ppe_guard.config import ModelSettings

    return YoloDetector(ModelSettings.model_validate_json(model_json))


def shared_detector() -> YoloDetector:
    """Process-wide model for stateless image inference (thread-safe via internal lock)."""
    return _shared_detector(settings().model.model_dump_json())


def session_detector(slot: str) -> YoloDetector:
    """A private model instance for one tracked stream in this browser session."""
    s = settings()
    key = f"_det_{slot}"
    sig = s.model.model_dump_json()
    entry = st.session_state.get(key)
    if entry is None or entry[0] != sig:
        with st.spinner("Loading detection model..."):
            entry = (sig, YoloDetector(s.model))
        st.session_state[key] = entry
    return entry[1]


# --------------------------------------------------------------------- styling
CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,.18);
    border-radius: 12px; padding: 14px 16px;
}
[data-testid="stMetricLabel"] p {font-size: .82rem; opacity: .8; text-transform: uppercase; letter-spacing: .04em;}
.ppe-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; font-weight:600;}
.ppe-ok   {background:rgba(22,163,74,.15); color:#16a34a;}
.ppe-bad  {background:rgba(220,38,38,.15); color:#dc2626;}
.ppe-warn {background:rgba(245,158,11,.18); color:#b45309;}
.ppe-feed {border-left: 4px solid #dc2626; padding: 6px 10px; margin-bottom: 6px;
           background: var(--secondary-background-color); border-radius: 6px; font-size: .88rem;}
.ppe-feed small {opacity:.7}
.ppe-hero h1 {margin-bottom: 0;}
.ppe-hero p {opacity: .75; margin-top: .2rem;}
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='ppe-hero'><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)


def badge(text: str, kind: str = "ok") -> str:
    return f"<span class='ppe-badge ppe-{kind}'>{text}</span>"


def model_banner(det: YoloDetector, required: list[str]) -> None:
    info = det.info
    missing = [i for i in required if i not in info.supported_items]
    if info.demo_mode:
        st.warning(
            f"**Demo mode** - PPE weights not found, running `{info.weights}` (people only). "
            "PPE compliance can't be judged until you train or add a PPE model "
            "(see README → *Train the model*, then set *Model weights* in Settings).",
            icon="⚠️",
        )
    elif missing:
        st.info(f"The loaded model can't detect: {', '.join(nice(m) for m in missing)}. Those checks are skipped.",
                icon="ℹ️")


def nice(item: str) -> str:
    return DISPLAY_NAMES.get(item, item.replace("_", " ").title())


def nice_list(items: str | list[str]) -> str:
    if isinstance(items, str):
        items = [i for i in items.split(",") if i]
    return ", ".join(nice(i) for i in items)


# ------------------------------------------------------------------ utilities
def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_upload(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes() if ok else b""


@st.cache_data(show_spinner=False)
def beep_wav(freq: int = 880, ms: int = 450) -> bytes:
    rate = 22050
    t = np.linspace(0, ms / 1000, int(rate * ms / 1000), False)
    tone = np.sin(2 * np.pi * freq * t) * np.sin(2 * np.pi * 4 * t).clip(0, 1)  # pulsed
    pcm = (tone * 0.5 * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm.tobytes())
    return buf.getvalue()


def play_alert_sound(container) -> None:
    # A fresh element each time so the browser autoplays it again.
    container.audio(beep_wav(), format="audio/wav", autoplay=True)


def date_range_picker(key: str, default_days: int = 7) -> tuple[float, float, str]:
    presets = {"Today": 0, "Last 24 hours": 1, "Last 7 days": 7, "Last 30 days": 30, "Custom": -1}
    choice = st.selectbox("Period", list(presets), index=2 if default_days == 7 else 0, key=f"{key}_preset")
    now = datetime.now()
    if choice == "Today":
        start = datetime.combine(date.today(), dtime.min)
        end = now + timedelta(minutes=1)
    elif choice == "Custom":
        d = st.date_input("Dates", (date.today() - timedelta(days=7), date.today()), key=f"{key}_dates")
        if isinstance(d, (tuple, list)):
            d0, d1 = (d[0], d[-1]) if d else (date.today(), date.today())
        else:
            d0 = d1 = d
        start = datetime.combine(d0, dtime.min)
        end = datetime.combine(d1, dtime.min) + timedelta(days=1)
    else:
        start = now - timedelta(days=presets[choice] or 1)
        end = now + timedelta(minutes=1)
    return start.timestamp(), end.timestamp(), choice


def subjects_table(subjects) -> pd.DataFrame:
    rows = []
    for s in subjects:
        row = {"Worker": s.subject_id, "Status": s.state.title(), "Confidence": round(s.confidence, 2)}
        for item, st_ in s.items.items():
            row[nice(item)] = {"ok": "✅", "missing": "❌", "unknown": "❔", "unsupported": "—"}[st_.status]
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_ago(ts: float) -> str:
    d = time.time() - ts
    if d < 60:
        return f"{int(d)}s ago"
    if d < 3600:
        return f"{int(d // 60)}m ago"
    if d < 86400:
        return f"{int(d // 3600)}h ago"
    return datetime.fromtimestamp(ts).strftime("%b %d %H:%M")


def to_json(obj) -> str:
    return json.dumps(obj, default=str, indent=2)
