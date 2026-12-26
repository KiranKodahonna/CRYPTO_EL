"""Optional append-only hash-chained SQLite lifecycle ledger (zero blockchain)."""

from __future__ import annotations

import datetime
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def _compute_entry_hash(
    prev_hash: str,
    event_type: str,
    doc_id: str,
    created_at: str,
    payload_json: str,
) -> str:
    raw = f"{prev_hash}|{event_type}|{doc_id}|{created_at}|{payload_json}".encode("utf-8")
    return hashlib.blake2b(raw, digest_size=32).hexdigest()


class HashChainedLedger:
    """Lightweight tamper-evident log tracking ISSUE, REVOKE, and VERIFY events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ledger_entries (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def append(self, event_type: str, doc_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        created_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT entry_hash FROM ledger_entries ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(row[0]) if row else GENESIS_HASH
            entry_hash = _compute_entry_hash(prev_hash, event_type, doc_id, created_at, payload_json)
            cur = conn.execute(
                """
                INSERT INTO ledger_entries (created_at, event_type, doc_id, payload_json, prev_hash, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (created_at, event_type, doc_id, payload_json, prev_hash, entry_hash),
            )
            conn.commit()
            return {
                "seq": int(cur.lastrowid),
                "created_at": created_at,
                "event_type": event_type,
                "doc_id": doc_id,
                "prev_hash": prev_hash,
                "entry_hash": entry_hash,
            }

    def get_doc_status(self, doc_id: str) -> str:
        """Return ACTIVE, REVOKED, or UNKNOWN based on lifecycle events."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT event_type FROM ledger_entries
                WHERE doc_id = ? AND event_type IN ('ISSUE', 'REVOKE')
                ORDER BY seq ASC
                """,
                (doc_id,),
            ).fetchall()
        if not rows:
            return "UNKNOWN"
        status = "UNKNOWN"
        for (evt,) in rows:
            if evt == "ISSUE":
                status = "ACTIVE"
            elif evt == "REVOKE":
                status = "REVOKED"
        return status

    def verify_chain(self) -> tuple[bool, int]:
        """Recompute every hash link from genesis. Returns (is_valid, entry_count)."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT seq, created_at, event_type, doc_id, payload_json, prev_hash, entry_hash
                FROM ledger_entries ORDER BY seq ASC
                """
            ).fetchall()

        expected_prev = GENESIS_HASH
        for _, created_at, event_type, doc_id, payload_json, prev_hash, entry_hash in rows:
            if prev_hash != expected_prev:
                return False, len(rows)
            recomputed = _compute_entry_hash(prev_hash, event_type, doc_id, created_at, payload_json)
            if recomputed != entry_hash:
                return False, len(rows)
            expected_prev = entry_hash
        return True, len(rows)
