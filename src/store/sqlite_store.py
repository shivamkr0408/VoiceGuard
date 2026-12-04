"""Durable idempotent SQLite persistence for audit outcomes.

Invariant: A call/policy pair has one current verdict, violations are replaced
atomically, audit entries are append-only and de-duplicated, and checkpoints
advance in the same transaction as their verdict. Different transcript payloads
sharing a call/policy key are permanently marked conflicted and fail closed.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.models import Verdict, VerdictStatus

StoreItem = tuple[Verdict, str | None, int | None, str | None]


class SQLiteStore:
    """SQLite WAL-backed store with idempotent verdict upserts."""

    def __init__(self, path: Path) -> None:
        """Create schema and configure WAL/busy timeout for concurrent readers."""
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path, timeout=30.0)
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.execute("PRAGMA busy_timeout=30000")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS verdicts (
                call_id TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                PRIMARY KEY (call_id, policy_version)
            );
            CREATE TABLE IF NOT EXISTS violations (
                call_id TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                payload TEXT NOT NULL,
                PRIMARY KEY (call_id, policy_version, ordinal),
                FOREIGN KEY (call_id, policy_version)
                    REFERENCES verdicts(call_id, policy_version) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                action TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (call_id, policy_version, fingerprint)
            );
            CREATE TABLE IF NOT EXISTS dead_letters (
                message_id TEXT PRIMARY KEY,
                call_id TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                raw_payload TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                source TEXT PRIMARY KEY,
                last_sequence INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS call_inputs (
                call_id TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                conflicted INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (call_id, policy_version)
            );
            CREATE TRIGGER IF NOT EXISTS audit_log_no_update
            BEFORE UPDATE ON audit_log BEGIN
                SELECT RAISE(ABORT, 'audit_log is append-only');
            END;
            CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
            BEFORE DELETE ON audit_log BEGIN
                SELECT RAISE(ABORT, 'audit_log is append-only');
            END;
            """
        )
        self._connection.commit()

    @staticmethod
    def _fingerprint(verdict: Verdict) -> str:
        """Hash semantic verdict content without volatile timestamp/latency fields."""
        content = {
            "status": verdict.status.value,
            "policy_version": verdict.policy_version,
            "violations": [item.model_dump(mode="json") for item in verdict.violations],
            "review_reasons": verdict.review_reasons,
        }
        return hashlib.sha256(
            json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def save_verdict(
        self,
        verdict: Verdict,
        source: str | None = None,
        sequence: int | None = None,
    ) -> bool:
        """Atomically upsert verdict/violations and optional source checkpoint."""
        return self.save_verdicts(((verdict, source, sequence, None),)) > 0

    def save_verdicts(self, items: Sequence[StoreItem]) -> int:
        """Persist a batch of verdicts and checkpoints in one transaction."""
        changed_count = 0
        with self._connection:
            for verdict, source, sequence, input_fingerprint in items:
                changed_count += self._save_one(verdict, source, sequence, input_fingerprint)
        return changed_count

    def _save_one(
        self,
        verdict: Verdict,
        source: str | None,
        sequence: int | None,
        input_fingerprint: str | None,
    ) -> int:
        """Apply one verdict while the caller owns the transaction."""
        connection = self._connection
        if input_fingerprint is not None:
            row = connection.execute(
                """
                SELECT fingerprint, conflicted FROM call_inputs
                WHERE call_id=? AND policy_version=?
                """,
                (verdict.call_id, verdict.policy_version),
            ).fetchone()
            prior_verdict = connection.execute(
                "SELECT 1 FROM verdicts WHERE call_id=? AND policy_version=?",
                (verdict.call_id, verdict.policy_version),
            ).fetchone()
            if row is None:
                is_untracked_existing_call = prior_verdict is not None
                connection.execute(
                    """
                    INSERT INTO call_inputs(call_id, policy_version, fingerprint, conflicted)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        verdict.call_id,
                        verdict.policy_version,
                        input_fingerprint,
                        int(is_untracked_existing_call),
                    ),
                )
                if is_untracked_existing_call:
                    verdict = fail_safe_verdict(
                        verdict.call_id,
                        verdict.policy_version,
                        "Cannot verify input identity for a previously stored call.",
                    )
            elif bool(row[1]) or row[0] != input_fingerprint:
                connection.execute(
                    """
                    UPDATE call_inputs SET conflicted=1
                    WHERE call_id=? AND policy_version=?
                    """,
                    (verdict.call_id, verdict.policy_version),
                )
                verdict = fail_safe_verdict(
                    verdict.call_id,
                    verdict.policy_version,
                    "Conflicting transcript payloads share this call identifier.",
                )

        payload = verdict.model_dump_json()
        fingerprint = self._fingerprint(verdict)
        row = connection.execute(
            "SELECT fingerprint FROM verdicts WHERE call_id=? AND policy_version=?",
            (verdict.call_id, verdict.policy_version),
        ).fetchone()
        changed = row is None or row[0] != fingerprint
        if changed:
            connection.execute(
                """
                INSERT INTO verdicts(call_id, policy_version, status, payload, fingerprint)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(call_id, policy_version) DO UPDATE SET
                    status=excluded.status, payload=excluded.payload,
                    fingerprint=excluded.fingerprint
                """,
                (
                    verdict.call_id,
                    verdict.policy_version,
                    verdict.status.value,
                    payload,
                    fingerprint,
                ),
            )
            connection.execute(
                "DELETE FROM violations WHERE call_id=? AND policy_version=?",
                (verdict.call_id, verdict.policy_version),
            )
            connection.executemany(
                """
                INSERT INTO violations(call_id, policy_version, ordinal, payload)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        verdict.call_id,
                        verdict.policy_version,
                        ordinal,
                        item.model_dump_json(),
                    )
                    for ordinal, item in enumerate(verdict.violations)
                ],
            )
            connection.execute(
                """
                INSERT OR IGNORE INTO audit_log
                    (call_id, policy_version, fingerprint, action)
                VALUES (?, ?, ?, ?)
                """,
                (
                    verdict.call_id,
                    verdict.policy_version,
                    fingerprint,
                    "UPSERT" if row is not None else "INSERT",
                ),
            )
        if source is not None and sequence is not None:
            connection.execute(
                """
                INSERT INTO checkpoints(source, last_sequence) VALUES (?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    last_sequence=MAX(last_sequence, excluded.last_sequence)
                """,
                (source, sequence),
            )
        return int(changed)

    def save_dead_letter(
        self,
        message_id: str,
        call_id: str,
        policy_version: str,
        raw_payload: Any,
        reason: str,
    ) -> None:
        """Persist malformed input for remediation without dropping its verdict."""
        serialized = json.dumps(raw_payload, default=str, sort_keys=True)
        with self._connection:
            self._connection.execute(
                """
                INSERT OR IGNORE INTO dead_letters
                    (message_id, call_id, policy_version, raw_payload, reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                (message_id, call_id, policy_version, serialized, reason),
            )

    def last_checkpoint(self, source: str) -> int:
        """Return the last durably committed input sequence for a source."""
        row = self._connection.execute(
            "SELECT last_sequence FROM checkpoints WHERE source=?", (source,)
        ).fetchone()
        return int(row[0]) if row else 0

    def clear_checkpoint(self, source: str) -> None:
        """Clear a source checkpoint to force a complete replay."""
        with self._connection:
            self._connection.execute("DELETE FROM checkpoints WHERE source=?", (source,))

    def get_verdicts(self, policy_version: str | None = None) -> tuple[Verdict, ...]:
        """Load stored verdicts, optionally filtered by immutable policy version."""
        if policy_version is None:
            rows = self._connection.execute("SELECT payload FROM verdicts ORDER BY rowid")
        else:
            rows = self._connection.execute(
                "SELECT payload FROM verdicts WHERE policy_version=? ORDER BY call_id",
                (policy_version,),
            )
        return tuple(Verdict.model_validate_json(row[0]) for row in rows)

    def get_recent_verdicts(
        self, limit: int = 100, status: VerdictStatus | None = None
    ) -> tuple[Verdict, ...]:
        """Return the newest stored verdicts without loading the complete store."""
        if limit < 1:
            raise ValueError("limit must be positive")
        if status is None:
            rows = self._connection.execute(
                "SELECT payload FROM verdicts ORDER BY rowid DESC LIMIT ?", (limit,)
            )
        else:
            rows = self._connection.execute(
                """
                SELECT payload FROM verdicts
                WHERE status=? ORDER BY rowid DESC LIMIT ?
                """,
                (status.value, limit),
            )
        return tuple(Verdict.model_validate_json(row[0]) for row in rows)

    def dashboard_counts(self) -> dict[str, dict[str, int]]:
        """Aggregate persisted verdicts and findings for the live dashboard."""
        statuses = {
            str(status): int(count)
            for status, count in self._connection.execute(
                "SELECT status, COUNT(*) FROM verdicts GROUP BY status"
            )
        }
        rules: Counter[str] = Counter()
        severities: Counter[str] = Counter()
        for (payload,) in self._connection.execute("SELECT payload FROM violations"):
            violation = json.loads(payload)
            rules[str(violation["rule_id"])] += 1
            severities[str(violation["severity"])] += 1
        return {
            "verdicts": dict(statuses),
            "violations_by_rule": dict(sorted(rules.items())),
            "violations_by_severity": dict(sorted(severities.items())),
        }

    def row_counts(self) -> dict[str, int]:
        """Return persisted verdict, violation, audit-log, and dead-letter counts."""
        return {
            table: self.count_rows(table)
            for table in ("verdicts", "violations", "audit_log", "dead_letters")
        }

    def count_rows(self, table: str) -> int:
        """Return row count for a known internal table, for metrics and tests."""
        allowed = {"verdicts", "violations", "audit_log", "dead_letters"}
        if table not in allowed:
            raise ValueError(f"Unsupported table: {table}")
        row = self._connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """Close the database connection."""
        self._connection.close()

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def fail_safe_verdict(call_id: str, policy_version: str, reason: str) -> Verdict:
    """Construct a stable review outcome for unparseable or poison input."""
    return Verdict(
        call_id=call_id,
        status=VerdictStatus.NEEDS_REVIEW,
        policy_version=policy_version,
        latency_ms=0.0,
        layer_trace=("INGEST_PARSE_ERROR", "DEAD_LETTER", "NEEDS_REVIEW"),
        review_reasons=(reason,),
    )
