"""Headless 24/7 monitoring service.

Runs every enabled camera from the config in its own thread, writes incidents
and stats to the shared database and sends notifications. The Streamlit
dashboard reads the same database, so monitoring keeps going when nobody has
the UI open.

    python -m ppe_guard.monitor            # all enabled cameras
    python -m ppe_guard.monitor --camera "Gate A"
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time

from ppe_guard.config import CameraConfig, Settings, load_settings
from ppe_guard.pipeline import FrameProcessor
from ppe_guard.services import build_detector, build_dispatcher, build_store, setup_logging
from ppe_guard.video import VideoSource

log = logging.getLogger("ppe_guard.monitor")


def run_camera(cam: CameraConfig, settings: Settings, store, dispatcher, stop: threading.Event) -> None:
    detector = build_detector(settings)  # one model per stream: tracker state is per instance
    proc = FrameProcessor(settings, detector, store, dispatcher, camera=cam.name, zone=cam.zone,
                          required_ppe=settings.required_ppe_for(cam), track=True)
    if proc.unsupported_required:
        log.warning("[%s] model cannot detect required items %s - they will be ignored", cam.name,
                    proc.unsupported_required)
    n = settings.streams.process_every_n_frames
    while not stop.is_set():
        try:
            src = VideoSource(cam.source, reconnect_delay=settings.streams.reconnect_delay_seconds).start()
        except ConnectionError as e:
            log.error("[%s] %s; retrying in %ss", cam.name, e, settings.streams.reconnect_delay_seconds)
            stop.wait(settings.streams.reconnect_delay_seconds)
            continue
        log.info("[%s] streaming from %s", cam.name, cam.source)
        i = 0
        try:
            while not stop.is_set():
                frame = src.read()
                if frame is None:
                    if not src.live:
                        log.info("[%s] end of file", cam.name)
                        return
                    continue
                i += 1
                if i % n:
                    continue
                res = proc.process(frame)
                for inc in res.incidents:
                    log.warning("[%s] ALERT %s missing %s (incident %s)", cam.name, inc.subject_id,
                                ",".join(inc.violations), inc.id)
        except Exception:
            log.exception("[%s] processing error; restarting stream", cam.name)
        finally:
            src.release()
            proc.flush_stats()


def main() -> None:
    parser = argparse.ArgumentParser(description="PPE Guard headless monitor")
    parser.add_argument("--camera", action="append", help="Only run these camera names (repeatable)")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings)
    store = build_store(settings)
    dispatcher = build_dispatcher(settings, store)
    cams = [c for c in settings.streams.cameras if c.enabled and (not args.camera or c.name in args.camera)]
    if not cams:
        log.error("No enabled cameras in config (streams.cameras). Nothing to do.")
        return
    log.info("Active notification channels: %s", [n.name for n in dispatcher.active] or "none")

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    threads = [threading.Thread(target=run_camera, args=(c, settings, store, dispatcher, stop), name=c.name,
                                daemon=True) for c in cams]
    for t in threads:
        t.start()
    last_purge = 0.0
    while not stop.is_set() and any(t.is_alive() for t in threads):
        if time.time() - last_purge > 3600:
            store.purge_older_than(settings.storage.retention_days)
            last_purge = time.time()
        stop.wait(1)
    stop.set()
    for t in threads:
        t.join(timeout=5)
    dispatcher.shutdown()
    log.info("Monitor stopped")


if __name__ == "__main__":
    main()
