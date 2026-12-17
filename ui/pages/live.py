"""Live monitoring: configured cameras, webcam/RTSP URLs, replayed files and browser webcams."""

from __future__ import annotations

import hashlib
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import streamlit as st

from ppe_guard import annotate
from ppe_guard.classes import PPE_ITEMS
from ppe_guard.pipeline import FrameProcessor
from ppe_guard.storage import Incident
from ui import common

cfg = common.settings()
common.page_header("Live Monitor", "Real-time PPE compliance detection with instant alerts")

MODES = ["Configured camera", "Webcam / RTSP URL", "Video file (replay as live)", "Browser webcam"]
DISPLAY_MAX_W = 1280

ss = st.session_state
ss.setdefault("live_running", False)
ss.setdefault("live_feed", deque(maxlen=10))
ss.setdefault("live_session", {"frames": 0, "incidents": 0, "started": None})

# ------------------------------------------------------------ source selection
with st.container(border=True):
    mode = st.radio("Source", MODES, horizontal=True, disabled=ss.live_running, key="live_mode")
    c1, c2, c3 = st.columns([2, 1.2, 1.2])
    source, camera_name, zone, cam_cfg = None, "Camera", "General", None

    if mode == "Configured camera":
        cams = cfg.streams.cameras
        if not cams:
            c1.info("No cameras configured yet - add them in **Settings → Cameras**.")
        else:
            labels = [f"{c.name}  ·  {c.zone}" + ("" if c.enabled else "  (disabled)") for c in cams]
            idx = c1.selectbox("Camera", range(len(cams)), format_func=lambda i: labels[i], disabled=ss.live_running)
            cam_cfg = cams[idx]
            source, camera_name, zone = cam_cfg.source, cam_cfg.name, cam_cfg.zone
            c2.text_input("Source", cam_cfg.source, disabled=True)
            c3.text_input("Zone", cam_cfg.zone, disabled=True)
    elif mode == "Webcam / RTSP URL":
        source = c1.text_input("Webcam index or stream URL", "0", help="0 = default webcam, or rtsp://user:pass@host/stream",
                               disabled=ss.live_running)
        camera_name = c2.text_input("Camera name", "Ad-hoc camera", disabled=ss.live_running)
        zone = c3.text_input("Zone", "General", disabled=ss.live_running)
    elif mode == "Video file (replay as live)":
        up = c1.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv", "webm"], disabled=ss.live_running)
        camera_name = c2.text_input("Camera name", "Replay", disabled=ss.live_running)
        zone = c3.text_input("Zone", "General", disabled=ss.live_running)
        if up is not None:
            upload_dir = cfg.storage.data_dir / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            data = up.getvalue()
            path = upload_dir / f"{hashlib.sha1(data).hexdigest()[:12]}{Path(up.name).suffix.lower()}"
            if not path.exists():
                path.write_bytes(data)
            source = str(path)
    else:
        camera_name = c2.text_input("Camera name", "Browser webcam")
        zone = c3.text_input("Zone", "General")
        c1.caption("Streams your browser's camera to the server over WebRTC - works on remote deployments too.")

    default_req = cfg.required_ppe_for(cam_cfg)
    o1, o2, o3, o4 = st.columns([2.2, 1, 1, 1])
    required = o1.multiselect("Required PPE", list(PPE_ITEMS), default_req, format_func=common.nice,
                              disabled=ss.live_running)
    every_n = o2.number_input("Process every Nth frame", 1, 10, cfg.streams.process_every_n_frames,
                              help="Raise on slow CPUs", disabled=ss.live_running)
    sound = o3.toggle("Alert sound", cfg.alerts.sound)
    record = o4.toggle("Log incidents", True, help="Save incidents to the database and send notifications",
                       disabled=ss.live_running)

if not required:
    st.warning("Select at least one required PPE item.")
    st.stop()

# ----------------------------------------------------------------- layout
controls = st.container()
left, right = st.columns([3, 1.25], gap="medium")
with left:
    status_ph = st.empty()
    video_ph = st.empty()
with right:
    kpi_ph = st.empty()
    st.markdown("##### Live alerts")
    feed_ph = st.empty()
    sound_ph = st.empty()


def render_kpis(summary=None, fps: float = 0.0, inf_ms: float = 0.0) -> None:
    sess = ss.live_session
    with kpi_ph.container():
        a, b = st.columns(2)
        a.metric("Workers", summary.workers if summary else 0)
        b.metric("Violations", summary.violators if summary else 0)
        rate = summary.compliance_rate if summary else None
        a.metric("Compliance", f"{rate:.0%}" if rate is not None else "—")
        b.metric("FPS", f"{fps:.1f}", help=f"Inference {inf_ms:.0f} ms/frame")
        st.caption(f"Session: {sess['frames']} frames · {sess['incidents']} incidents")


def render_feed() -> None:
    with feed_ph.container(height=330, border=False):
        if not ss.live_feed:
            st.caption("No alerts yet.")
        for inc in reversed(ss.live_feed):
            st.markdown(
                f"<div class='ppe-feed'><b>{inc.subject_id}</b> · {common.nice_list(inc.violations)}<br>"
                f"<small>{inc.camera} · {inc.when:%H:%M:%S}</small></div>",
                unsafe_allow_html=True,
            )


def announce(incidents: list[Incident]) -> None:
    for inc in incidents:
        ss.live_feed.append(inc)
        ss.live_session["incidents"] += 1
        st.toast(f"🚨 {inc.camera}: {inc.subject_id} missing {common.nice_list(inc.violations)}")
    if incidents and sound:
        common.play_alert_sound(sound_ph)


def show(img) -> None:
    h, w = img.shape[:2]
    if w > DISPLAY_MAX_W:
        img = cv2.resize(img, (DISPLAY_MAX_W, int(h * DISPLAY_MAX_W / w)), interpolation=cv2.INTER_AREA)
    video_ph.image(common.bgr_to_rgb(img), width="stretch")


render_kpis()
render_feed()

# =========================================================== browser (WebRTC)
if mode == "Browser webcam":
    try:
        import av
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
    except ImportError:
        st.error("`streamlit-webrtc` is not installed: `pip install streamlit-webrtc`")
        st.stop()

    det = common.session_detector("webrtc")
    with left:
        common.model_banner(det, required)
    sig = (camera_name, zone, tuple(required), every_n, record, cfg.model_dump_json())
    if ss.get("rtc_sig") != sig:
        proc = FrameProcessor(cfg, det, common.store() if record else None, common.dispatcher() if record else None,
                              camera=camera_name, zone=zone, required_ppe=required, track=True)
        ss.rtc_state = {"proc": proc, "q": queue.Queue(), "summary": None, "fps": 0.0, "ms": 0.0, "n": 0,
                        "last": None, "lock": threading.Lock()}
        ss.rtc_sig = sig
    state = ss.rtc_state

    def callback(frame: "av.VideoFrame") -> "av.VideoFrame":
        img = frame.to_ndarray(format="bgr24")
        with state["lock"]:
            state["n"] += 1
            if state["n"] % every_n and state["last"] is not None:
                subjects, dets, summary = state["last"]
                out = annotate.draw(img, subjects, dets, summary, fps=state["fps"], items=required)
            else:
                res = state["proc"].process(img)
                state["last"] = (res.subjects, res.detections, res.summary)
                state.update(summary=res.summary, fps=res.fps, ms=res.inference_ms)
                for inc in res.incidents:
                    state["q"].put(inc)
                out = res.annotated
        return av.VideoFrame.from_ndarray(out, format="bgr24")

    with left:
        ctx = webrtc_streamer(
            key="ppe-webrtc",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=callback,
            media_stream_constraints={"video": {"width": {"ideal": 1280}}, "audio": False},
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            async_processing=True,
        )
    while ctx.state.playing:
        new = []
        while not state["q"].empty():
            new.append(state["q"].get_nowait())
        announce(new)
        render_kpis(state["summary"], state["fps"], state["ms"])
        if new:
            render_feed()
        time.sleep(0.5)
    if not ctx.state.playing and state["proc"] is not None:
        state["proc"].flush_stats()
    st.stop()

# =================================================== server-side capture loop
b1, b2, _ = controls.columns([1.2, 1, 4])
# Both buttons always exist (only enabled state changes) so no stale button lingers during a run.
start = b1.button("Start monitoring", type="primary", icon=":material/play_arrow:", key="live_start",
                  disabled=ss.live_running or source in (None, ""))
stop = b2.button("Stop", icon=":material/stop:", key="live_stop", disabled=not ss.live_running)
if start:
    ss.live_running = True
    ss.live_feed.clear()
    ss.live_session = {"frames": 0, "incidents": 0, "started": time.time()}
    st.rerun()
if stop:
    ss.live_running = False
    st.rerun()
if not ss.live_running:
    with video_ph.container(border=True):
        st.markdown("#### Ready")
        st.caption("Choose a source and press **Start monitoring**. Alerts fire after a violation persists for "
                   f"{cfg.alerts.persistence_seconds:g}s on a tracked worker, then at most once per "
                   f"{cfg.alerts.cooldown_seconds:g}s per worker.")
    st.stop()

from ppe_guard.video import VideoSource  # noqa: E402

det = common.session_detector("live")
with left:
    common.model_banner(det, required)

src = VideoSource(source, reconnect_delay=cfg.streams.reconnect_delay_seconds)
try:
    src.start()
except ConnectionError as e:
    ss.live_running = False
    status_ph.error(f"Could not open source: {e}")
    st.stop()

replay = not src.live
video_fps = src.fps if src.fps and src.fps > 1 else 25.0
frame_idx = 0
clock = (lambda: frame_idx / video_fps) if replay else time.monotonic  # replay uses video time for alert timing

proc = FrameProcessor(cfg, det, common.store() if record else None, common.dispatcher() if record else None,
                      camera=camera_name, zone=zone, required_ppe=required, track=True, clock=clock)
det.reset_tracker()
status_ph.markdown(common.badge("● LIVE" if not replay else "● REPLAY", "bad") + f" &nbsp; **{camera_name}** · {zone}",
                   unsafe_allow_html=True)

min_dt = 1.0 / cfg.streams.max_display_fps
last_ui = last_show = 0.0
wall_start = time.monotonic()
try:
    while True:
        frame = src.read(timeout=5)
        if frame is None:
            if replay:
                status_ph.success("Replay finished.")
                break
            if src.error:
                status_ph.error(src.error)
                break
            status_ph.warning("Waiting for stream (reconnecting)...")
            continue
        frame_idx += 1
        if frame_idx % every_n:
            continue
        res = proc.process(frame, record=record)
        ss.live_session["frames"] += 1
        now = time.monotonic()
        if now - last_show >= min_dt or res.incidents:
            show(res.annotated)
            last_show = now
        announce(res.incidents)
        if res.incidents or now - last_ui > 0.75:
            render_kpis(res.summary, res.fps, res.inference_ms)
            render_feed()
            last_ui = now
        if replay:  # don't play faster than real time
            ahead = frame_idx / video_fps - (time.monotonic() - wall_start)
            if ahead > 0:
                time.sleep(min(ahead, 0.5))
finally:
    src.release()
    proc.flush_stats()

ss.live_running = False
controls.button("Reset", icon=":material/refresh:", key="live_reset")
