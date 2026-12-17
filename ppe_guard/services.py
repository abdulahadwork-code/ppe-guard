"""Factories and logging setup shared by the Streamlit app and the headless monitor."""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from ppe_guard.config import Settings
from ppe_guard.detector import YoloDetector
from ppe_guard.notifiers import NotificationDispatcher
from ppe_guard.storage import IncidentStore

_configured = False


def setup_logging(settings: Settings) -> None:
    global _configured
    if _configured:
        return
    log_dir: Path = settings.storage.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(settings.log_level.upper())
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    file = logging.handlers.RotatingFileHandler(log_dir / "ppe_guard.log", maxBytes=5_000_000, backupCount=5,
                                                encoding="utf-8")
    file.setFormatter(fmt)
    root.addHandler(console)
    root.addHandler(file)
    for noisy in ("urllib3", "PIL", "matplotlib", "aioice", "aiortc"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _configured = True


def build_store(settings: Settings) -> IncidentStore:
    return IncidentStore(settings.storage.db_path, settings.storage.snapshot_dir)


def build_detector(settings: Settings) -> YoloDetector:
    return YoloDetector(settings.model)


def build_dispatcher(settings: Settings, store: IncidentStore | None) -> NotificationDispatcher:
    return NotificationDispatcher(
        settings.notify,
        settings.site_name,
        max_per_minute=settings.alerts.max_alerts_per_minute,
        on_sent=store.mark_notified if store else None,
    )
