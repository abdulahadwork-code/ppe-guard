"""SQLite persistence for incidents and aggregated compliance statistics.

SQLite in WAL mode supports one writer plus many concurrent readers, which fits
this app: monitoring threads write, dashboard pages read. A new connection is
opened per operation so the store is safe to share across threads.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id            TEXT PRIMARY KEY,
    ts            REAL NOT NULL,
    camera        TEXT NOT NULL,
    zone          TEXT NOT NULL,
    subject_id    TEXT NOT NULL,
    violations    TEXT NOT NULL,
    confidence    REAL,
    snapshot      TEXT,
    acknowledged  INTEGER NOT NULL DEFAULT 0,
    ack_by        TEXT,
    ack_ts        REAL,
    notes         TEXT,
    notified      TEXT
);
CREATE INDEX IF NOT EXISTS idx_incidents_ts ON incidents(ts);
CREATE INDEX IF NOT EXISTS idx_incidents_camera ON incidents(camera, ts);

CREATE TABLE IF NOT EXISTS frame_stats (
    ts             REAL NOT NULL,
    camera         TEXT NOT NULL,
    zone           TEXT NOT NULL,
    frames         INTEGER NOT NULL,
    worker_obs     INTEGER NOT NULL,
    compliant_obs  INTEGER NOT NULL,
    violator_obs   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stats_ts ON frame_stats(ts);
"""


@dataclass
class Incident:
    camera: str
    zone: str
    subject_id: str
    violations: list[str]
    confidence: float | None = None
    ts: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    snapshot: str | None = None
    notified: list[str] = field(default_factory=list)

    @property
    def when(self) -> datetime:
        return datetime.fromtimestamp(self.ts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time"] = self.when.isoformat(timespec="seconds")
        return d


class IncidentStore:
    def __init__(self, db_path: Path, snapshot_dir: Path):
        self.db_path = Path(db_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---------------------------------------------------------------- writes
    def save_snapshot(self, incident: Incident, image_bgr: np.ndarray, quality: int = 85) -> str:
        day_dir = self.snapshot_dir / incident.when.strftime("%Y-%m-%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        path = day_dir / f"{incident.id}.jpg"
        ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        path.write_bytes(buf.tobytes())
        incident.snapshot = str(path)
        return incident.snapshot

    def add_incident(self, inc: Incident) -> None:
        with self._write_lock, self._conn() as c:
            c.execute(
                "INSERT INTO incidents (id, ts, camera, zone, subject_id, violations, confidence, snapshot, notified)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (inc.id, inc.ts, inc.camera, inc.zone, inc.subject_id, ",".join(inc.violations),
                 inc.confidence, inc.snapshot, ",".join(inc.notified)),
            )

    def mark_notified(self, incident_id: str, channels: list[str]) -> None:
        with self._write_lock, self._conn() as c:
            c.execute("UPDATE incidents SET notified=? WHERE id=?", (",".join(channels), incident_id))

    def acknowledge(self, ids: list[str], by: str = "operator", notes: str | None = None) -> int:
        if not ids:
            return 0
        with self._write_lock, self._conn() as c:
            q = ",".join("?" * len(ids))
            cur = c.execute(
                f"UPDATE incidents SET acknowledged=1, ack_by=?, ack_ts=?, notes=COALESCE(?, notes) WHERE id IN ({q})",
                (by, time.time(), notes, *ids),
            )
            return cur.rowcount

    def delete(self, ids: list[str]) -> int:
        if not ids:
            return 0
        q = ",".join("?" * len(ids))
        with self._write_lock, self._conn() as c:
            snaps = [r["snapshot"] for r in c.execute(f"SELECT snapshot FROM incidents WHERE id IN ({q})", ids)]
            cur = c.execute(f"DELETE FROM incidents WHERE id IN ({q})", ids)
        for s in snaps:
            if s:
                Path(s).unlink(missing_ok=True)
        return cur.rowcount

    def add_frame_stats(self, camera: str, zone: str, frames: int, workers: int, compliant: int, violators: int,
                        ts: float | None = None) -> None:
        with self._write_lock, self._conn() as c:
            c.execute(
                "INSERT INTO frame_stats VALUES (?,?,?,?,?,?,?)",
                (ts or time.time(), camera, zone, frames, workers, compliant, violators),
            )

    def purge_older_than(self, days: int) -> int:
        cutoff = time.time() - days * 86400
        with self._conn() as c:
            ids = [r["id"] for r in c.execute("SELECT id FROM incidents WHERE ts < ?", (cutoff,))]
        n = self.delete(ids)
        with self._write_lock, self._conn() as c:
            c.execute("DELETE FROM frame_stats WHERE ts < ?", (cutoff,))
        if n:
            log.info("Retention: purged %d incidents older than %d days", n, days)
        return n

    # ----------------------------------------------------------------- reads
    def incidents_df(self, start: float | None = None, end: float | None = None, cameras: list[str] | None = None,
                     acknowledged: bool | None = None, limit: int | None = None) -> pd.DataFrame:
        where, params = ["1=1"], []
        if start is not None:
            where.append("ts >= ?"); params.append(start)
        if end is not None:
            where.append("ts < ?"); params.append(end)
        if cameras:
            where.append(f"camera IN ({','.join('?' * len(cameras))})"); params.extend(cameras)
        if acknowledged is not None:
            where.append("acknowledged = ?"); params.append(int(acknowledged))
        sql = f"SELECT * FROM incidents WHERE {' AND '.join(where)} ORDER BY ts DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._conn() as c:
            df = pd.read_sql_query(sql, c, params=params)
        if not df.empty:
            df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(_local_tz()).dt.tz_localize(None)
            df["acknowledged"] = df["acknowledged"].astype(bool)
        return df

    def stats_df(self, start: float | None = None, end: float | None = None,
                 cameras: list[str] | None = None) -> pd.DataFrame:
        where, params = ["1=1"], []
        if start is not None:
            where.append("ts >= ?"); params.append(start)
        if end is not None:
            where.append("ts < ?"); params.append(end)
        if cameras:
            where.append(f"camera IN ({','.join('?' * len(cameras))})"); params.extend(cameras)
        with self._conn() as c:
            df = pd.read_sql_query(f"SELECT * FROM frame_stats WHERE {' AND '.join(where)} ORDER BY ts", c, params=params)
        if not df.empty:
            df["time"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(_local_tz()).dt.tz_localize(None)
        return df

    def cameras(self) -> list[str]:
        with self._conn() as c:
            rows = c.execute("SELECT DISTINCT camera FROM incidents UNION SELECT DISTINCT camera FROM frame_stats")
            return sorted(r[0] for r in rows)

    def count_unacknowledged(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM incidents WHERE acknowledged=0").fetchone()[0])


def _local_tz():
    return datetime.now().astimezone().tzinfo
