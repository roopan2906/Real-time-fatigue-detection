"""Fatigue-event persistence: MongoDB when configured, SQLite (or JSONL) otherwise.

Backends, in the order they are tried:

1. **MongoDB** — used when ``MONGO_URI`` is set and a ping succeeds within
   ``MONGO_PING_TIMEOUT_MS`` (default 400 ms, so a dead container never stalls a frame).
2. **SQLite** — ``data/events.db``, table ``fatigue_events``; WAL mode + one lock so the
   FastAPI worker pool and Streamlit can share the file.
3. **JSONL** — appended to ``data/events.jsonl`` if even SQLite is unusable (read-only FS).

The public surface is deliberately tiny and identical on every backend:

    logger = get_event_logger()
    logger.log_event(session_id="s1", risk_score=0.82, risk_band="high",
                     features={...}, source="api", action_taken="walk")
    logger.get_recent(session_id="s1", limit=20)
    logger.clear_session("s1")

CLI:  ``python src/event_logger.py --recent 10``
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sqlite3
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR, SETTINGS, get_logger  # noqa: E402

log = get_logger("aura.events")

TABLE = "fatigue_events"
VALID_SOURCES = ("api", "stream", "demo", "cli", "test", "webcam")


def _json_default(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
@dataclass
class EventRecord:
    """A persisted fatigue event (the contract shared by both backends)."""

    event_id: str
    timestamp: str
    session_id: str
    risk_score: float
    risk_band: str
    features: dict[str, Any]
    source: str
    action_taken: Optional[str] = None
    duration_s: Optional[float] = None
    device: Optional[str] = None


class _MongoBackend:
    name = "mongo"

    def __init__(self, uri: str, db: str, collection: str) -> None:
        from pymongo import MongoClient, errors  # local import: optional dependency

        self._errors = errors
        self.client = MongoClient(uri, serverSelectionTimeoutMS=400, connectTimeoutMS=400)
        self.col = self.client[db][collection]
        self.col.create_index("timestamp")
        self.col.create_index([("session_id", 1), ("timestamp", -1)])
        self.col.create_index("event_id", unique=True, sparse=True)

    def insert(self, doc: dict[str, Any]) -> None:
        self.col.insert_one(doc)

    def recent(self, session_id: str | None, limit: int) -> list[dict[str, Any]]:
        query = {"session_id": session_id} if session_id else {}
        cur = self.col.find(query, {"_id": 0}).sort("timestamp", -1).limit(int(limit))
        return list(cur)

    def count(self, session_id: str | None = None) -> int:
        return self.col.count_documents({"session_id": session_id} if session_id else {})

    def clear(self, session_id: str | None) -> int:
        res = self.col.delete_many({"session_id": session_id} if session_id else {})
        return int(res.deleted_count)

    def ping(self) -> bool:
        try:
            self.client.admin.command("ping")
            return True
        except Exception:
            return False


class _SQLiteBackend:
    name = "sqlite"

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {TABLE} (
                    event_id     TEXT PRIMARY KEY,
                    timestamp    TEXT NOT NULL,
                    session_id   TEXT NOT NULL,
                    risk_score   REAL NOT NULL,
                    risk_band    TEXT NOT NULL,
                    features     TEXT NOT NULL,
                    source       TEXT,
                    action_taken TEXT,
                    duration_s   REAL,
                    device       TEXT
                )"""
        )
        self._conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{TABLE}_session ON {TABLE}(session_id, timestamp DESC)")
        self._conn.commit()

    def insert(self, doc: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                f"INSERT OR REPLACE INTO {TABLE} "
                "(event_id, timestamp, session_id, risk_score, risk_band, features, source, action_taken, duration_s, device) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    doc["event_id"],
                    doc["timestamp"],
                    doc["session_id"],
                    float(doc["risk_score"]),
                    doc["risk_band"],
                    json.dumps(doc.get("features") or {}, default=_json_default),
                    doc.get("source"),
                    doc.get("action_taken"),
                    doc.get("duration_s"),
                    doc.get("device"),
                ),
            )
            self._conn.commit()

    def recent(self, session_id: str | None, limit: int) -> list[dict[str, Any]]:
        q = f"SELECT * FROM {TABLE}" + (" WHERE session_id=?" if session_id else "") + " ORDER BY timestamp DESC LIMIT ?"
        args = (session_id, int(limit)) if session_id else (int(limit),)
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["features"] = json.loads(d.get("features") or "{}")
            except json.JSONDecodeError:
                d["features"] = {}
            out.append(d)
        return out

    def count(self, session_id: str | None = None) -> int:
        q = f"SELECT COUNT(*) c FROM {TABLE}" + (" WHERE session_id=?" if session_id else "")
        with self._lock:
            row = self._conn.execute(q, (session_id,) if session_id else ()).fetchone()
        return int(row["c"])

    def clear(self, session_id: str | None) -> int:
        q = f"DELETE FROM {TABLE}" + (" WHERE session_id=?" if session_id else "")
        with self._lock:
            cur = self._conn.execute(q, (session_id,) if session_id else ())
            self._conn.commit()
        return int(cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0)

    def ping(self) -> bool:
        return True


class _JSONLBackend:
    """Last-resort append-only store (read-only-safe, no binary deps)."""

    name = "jsonl"

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()

    def insert(self, doc: dict[str, Any]) -> None:
        with self._lock:
            with self.path.open("a") as fh:
                fh.write(json.dumps(doc, default=_json_default) + "\n")

    def _all(self) -> Iterable[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open() as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def recent(self, session_id: str | None, limit: int) -> list[dict[str, Any]]:
        rows = [r for r in self._all() if not session_id or r.get("session_id") == session_id]
        return sorted(rows, key=lambda r: r.get("timestamp", ""), reverse=True)[: int(limit)]

    def count(self, session_id: str | None = None) -> int:
        return len([r for r in self._all() if not session_id or r.get("session_id") == session_id])

    def clear(self, session_id: str | None) -> int:
        rows = self._all()
        keep = [r for r in rows if session_id and r.get("session_id") != session_id]
        n_removed = len(rows) - len(keep)
        if not session_id:
            keep = []
            n_removed = len(rows)
        with self._lock:
            self.path.write_text("".join(json.dumps(r, default=_json_default) + "\n" for r in keep))
        return n_removed

    def ping(self) -> bool:
        return True


# --------------------------------------------------------------------------- #
# Facade
# --------------------------------------------------------------------------- #
class EventLogger:
    """Backend-agnostic fatigue event store."""

    def __init__(self, backend: str | None = None, *, quiet: bool = False) -> None:
        self.preferred = (backend or SETTINGS.db_backend or "auto").lower()
        self._backend_obj: Any = None
        self._fallback_note = ""
        self._quiet = quiet
        self._lock = threading.Lock()
        self.events_written = 0
        self._connect()

    # -- setup ------------------------------------------------------------- #
    def _connect(self) -> None:
        want = self.preferred
        if want in ("auto", "mongo") and SETTINGS.mongo_uri:
            try:
                be = _MongoBackend(SETTINGS.mongo_uri, SETTINGS.mongo_db, SETTINGS.mongo_collection)
                if be.ping():
                    self._backend_obj = be
                    if not self._quiet:
                        log.info("event store: MongoDB %s/%s", SETTINGS.mongo_db, SETTINGS.mongo_collection)
                    return
                raise RuntimeError("ping failed")
            except Exception as exc:
                self._fallback_note = f"mongo unavailable ({exc.__class__.__name__})"
                if want == "mongo":
                    log.warning("MONGO_URI set but unreachable -> SQLite fallback: %s", exc)
                else:
                    log.info("Mongo not reachable, using SQLite (%s)", exc)
        elif want in ("auto", "mongo") and not SETTINGS.mongo_uri:
            self._fallback_note = "MONGO_URI empty"
        try:
            self._backend_obj = _SQLiteBackend(SETTINGS.sqlite_path)
            if not self._quiet and want != "sqlite":
                log.info("event store: SQLite %s", SETTINGS.sqlite_path)
            return
        except Exception as exc:  # pragma: no cover - exotic FS failures
            log.warning("SQLite unusable (%s) -> JSONL", exc)
        self._backend_obj = _JSONLBackend(Path(str(SETTINGS.sqlite_path) + ".jsonl"))
        self._fallback_note = self._fallback_note or "sqlite failed"

    @property
    def backend(self) -> str:
        return getattr(self._backend_obj, "name", "memory")

    def describe(self) -> str:
        """Human-readable backend location, e.g. ``sqlite:/path/to/events.db``."""
        loc = getattr(self._backend_obj, "path", None) or getattr(self._backend_obj, "col", None)
        if loc is None:
            where = "?"
        elif isinstance(loc, pathlib.PurePath):
            where = str(loc)
        elif hasattr(loc, "full_name"):  # pymongo Collection
            where = loc.full_name
        else:
            where = str(loc)
        return f"{self.backend}:{where}"

    # -- writes ------------------------------------------------------------ #
    def log_event(
        self,
        *,
        session_id: str,
        risk_score: float,
        risk_band: str,
        features: dict[str, Any] | None = None,
        source: str = "api",
        action_taken: str | None = None,
        event_time: float | str | None = None,
        duration_s: float | None = None,
        device: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist one fatigue event; returns the stored document.

        Never raises: a logging failure degrades to a warning so detection keeps running.
        """
        doc: dict[str, Any] = {
            "event_id": event_id or str(uuid.uuid4()),
            "timestamp": event_time if isinstance(event_time, str) else _now_iso(),
            "session_id": str(session_id),
            "risk_score": round(float(risk_score), 4),
            "risk_band": str(risk_band),
            "features": features or {},
            "source": source if source in VALID_SOURCES else "api",
            "action_taken": action_taken,
            "duration_s": duration_s,
            "device": device,
        }
        try:
            with self._lock:
                self._backend_obj.insert(doc)
            self.events_written += 1
        except Exception as exc:  # pragma: no cover
            log.warning("failed to persist event: %s", exc)
        return doc

    # -- reads ------------------------------------------------------------- #
    def get_recent(self, session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        try:
            return self._backend_obj.recent(session_id, limit)
        except Exception as exc:  # pragma: no cover
            log.warning("read failed: %s", exc)
            return []

    def count(self, session_id: str | None = None) -> int:
        try:
            return self._backend_obj.count(session_id)
        except Exception:  # pragma: no cover
            return 0

    def clear_session(self, session_id: str | None = None) -> int:
        """Delete a session's events (``None`` = everything). Returns rows removed."""
        try:
            n = self._backend_obj.clear(session_id)
            log.info("cleared %d events (%s)", n, session_id or "*")
            return n
        except Exception as exc:  # pragma: no cover
            log.warning("clear failed: %s", exc)
            return 0

    def health(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "reachable": bool(self._backend_obj and self._backend_obj.ping()),
            "events": self.count(),
            "written_this_process": self.events_written,
            "fallback_note": self._fallback_note,
            "mongo_uri_set": bool(SETTINGS.mongo_uri),
            "sqlite_path": str(SETTINGS.sqlite_path),
        }


# --------------------------------------------------------------------------- #
# Singleton
# --------------------------------------------------------------------------- #
_SINGLETON: EventLogger | None = None


def get_event_logger(backend: str | None = None, *, force_new: bool = False) -> EventLogger:
    """Process-wide logger instance (cheap to reuse; thread-safe writes)."""
    global _SINGLETON
    if _SINGLETON is None or force_new or (backend and backend != _SINGLETON.preferred):
        _SINGLETON = EventLogger(backend)
    return _SINGLETON


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect / exercise the fatigue event store")
    ap.add_argument("--recent", type=int, default=10)
    ap.add_argument("--session", default=None)
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--demo", action="store_true", help="write one synthetic event then read it back")
    args = ap.parse_args(argv)

    logger = get_event_logger()
    print("backend       :", logger.describe())
    print("health        :", logger.health())
    if args.demo:
        doc = logger.log_event(
            session_id=args.session or "cli-demo",
            risk_score=0.81,
            risk_band="high",
            features={"ear": 0.42, "perclos": 0.55, "blink_rate": 4.0, "pitch": 18.2},
            source="cli",
            action_taken="walk",
        )
        print("wrote         :", doc["event_id"])
    rows = logger.get_recent(args.session, args.recent)
    print(f"recent ({len(rows)}):")
    for r in rows:
        print(
            f"  {r['timestamp']}  {r['session_id']:14s}  {r['risk_band']:6s}  "
            f"{r['risk_score']:.3f}  src={r.get('source')}  tip={r.get('action_taken')}"
        )
    if args.clear:
        print("removed       :", logger.clear_session(args.session))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
