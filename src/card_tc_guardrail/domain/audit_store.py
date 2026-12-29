"""Append-only SQLite + JSONL compliance audit store for CFPB/RBI/FCA traceability."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def text_sha256(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


@dataclass
class AuditRecord:
    audit_id: str
    timestamp_utc: str
    issuer: str
    product: str
    task: str
    mode_requested: str
    mode_executed: str
    escalated: bool
    profile: str
    input_sha256: str
    reference_sha256: str
    output_sha256: str
    probability: float
    threshold: float
    action: str
    escalation_reason: Optional[str]
    numeric_mismatch_count: int
    claim_verdicts: List[Dict[str, Any]]
    latency_ms: float
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "timestamp_utc": self.timestamp_utc,
            "issuer": self.issuer,
            "product": self.product,
            "task": self.task,
            "mode_requested": self.mode_requested,
            "mode_executed": self.mode_executed,
            "escalated": self.escalated,
            "profile": self.profile,
            "input_sha256": self.input_sha256,
            "reference_sha256": self.reference_sha256,
            "output_sha256": self.output_sha256,
            "probability": self.probability,
            "threshold": self.threshold,
            "action": self.action,
            "escalation_reason": self.escalation_reason,
            "numeric_mismatch_count": self.numeric_mismatch_count,
            "claim_verdicts": self.claim_verdicts,
            "latency_ms": self.latency_ms,
            "warnings": self.warnings,
        }


class ComplianceAuditStore:
    """Thread-safe append-only SQLite + JSONL audit store.

    Stores SHA-256 digests of customer prompts, reference T&C passages, and chatbot outputs
    rather than raw PII, alongside calibrated risk probabilities, claim-level verdicts,
    guardrail actions, and execution telemetry.
    """

    def __init__(
        self,
        db_path: Path | str,
        jsonl_path: Optional[Path | str] = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else self.db_path.with_suffix(".jsonl")
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS guardrail_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    audit_id TEXT UNIQUE NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    issuer TEXT NOT NULL,
                    product TEXT NOT NULL,
                    task TEXT NOT NULL,
                    mode_requested TEXT NOT NULL,
                    mode_executed TEXT NOT NULL,
                    escalated INTEGER NOT NULL,
                    profile TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL,
                    reference_sha256 TEXT NOT NULL,
                    output_sha256 TEXT NOT NULL,
                    probability REAL NOT NULL,
                    threshold REAL NOT NULL,
                    action TEXT NOT NULL,
                    escalation_reason TEXT,
                    numeric_mismatch_count INTEGER NOT NULL,
                    claim_verdicts_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    warnings_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_ts ON guardrail_audit_logs (timestamp_utc DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_action ON guardrail_audit_logs (action)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_issuer ON guardrail_audit_logs (issuer)"
            )
            conn.commit()

    def record(
        self,
        *,
        question: str,
        history: str,
        reference: str,
        response: str,
        verdict: Any,
        issuer: str = "unspecified",
        product: str = "unspecified",
    ) -> AuditRecord:
        """Append a single compliance audit record to both SQLite and JSONL."""
        audit_id = f"aud_{uuid.uuid4().hex[:16]}"
        ts = datetime.now(timezone.utc).isoformat()
        input_digest = text_sha256(f"{question}\n---\n{history}")
        ref_digest = text_sha256(reference)
        out_digest = text_sha256(response)

        claim_verdicts = [
            {
                "claim": c.get("claim", ""),
                "verdict": c.get("verdict", "UNSUPPORTED"),
                "entailment": round(float(c.get("entailment", 0.0)), 4),
                "contradiction": round(float(c.get("contradiction", 0.0)), 4),
                "judge_not_supported": round(float(c.get("judge_not_supported", 0.0)), 4),
            }
            for c in getattr(verdict, "claims", [])
        ]
        decision = getattr(verdict, "decision", None)
        numeric_audit = getattr(verdict, "numeric_audit", None)

        rec = AuditRecord(
            audit_id=audit_id,
            timestamp_utc=ts,
            issuer=issuer or "unspecified",
            product=product or "unspecified",
            task=str(verdict.task),
            mode_requested=str(verdict.mode_requested),
            mode_executed=str(verdict.mode_executed),
            escalated=bool(verdict.escalated),
            profile=str(decision.profile if decision else "standard"),
            input_sha256=input_digest,
            reference_sha256=ref_digest,
            output_sha256=out_digest,
            probability=round(float(verdict.probability), 6),
            threshold=round(float(verdict.threshold), 4),
            action=str(decision.action.value if decision else ("BLOCK_AND_FALLBACK" if verdict.hallucinated else "ALLOW")),
            escalation_reason=decision.escalation_reason if decision else None,
            numeric_mismatch_count=int(numeric_audit.mismatch_count if numeric_audit else 0),
            claim_verdicts=claim_verdicts,
            latency_ms=round(float(verdict.seconds) * 1000.0, 2),
            warnings=list(getattr(verdict, "warnings", [])),
        )

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO guardrail_audit_logs (
                        audit_id, timestamp_utc, issuer, product, task,
                        mode_requested, mode_executed, escalated, profile,
                        input_sha256, reference_sha256, output_sha256,
                        probability, threshold, action, escalation_reason,
                        numeric_mismatch_count, claim_verdicts_json,
                        latency_ms, warnings_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.audit_id,
                        rec.timestamp_utc,
                        rec.issuer,
                        rec.product,
                        rec.task,
                        rec.mode_requested,
                        rec.mode_executed,
                        int(rec.escalated),
                        rec.profile,
                        rec.input_sha256,
                        rec.reference_sha256,
                        rec.output_sha256,
                        rec.probability,
                        rec.threshold,
                        rec.action,
                        rec.escalation_reason,
                        rec.numeric_mismatch_count,
                        json.dumps(rec.claim_verdicts),
                        rec.latency_ms,
                        json.dumps(rec.warnings),
                    ),
                )
                conn.commit()
            with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec.to_dict()) + "\n")

        return rec

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> AuditRecord:
        return AuditRecord(
            audit_id=row["audit_id"],
            timestamp_utc=row["timestamp_utc"],
            issuer=row["issuer"],
            product=row["product"],
            task=row["task"],
            mode_requested=row["mode_requested"],
            mode_executed=row["mode_executed"],
            escalated=bool(row["escalated"]),
            profile=row["profile"],
            input_sha256=row["input_sha256"],
            reference_sha256=row["reference_sha256"],
            output_sha256=row["output_sha256"],
            probability=float(row["probability"]),
            threshold=float(row["threshold"]),
            action=row["action"],
            escalation_reason=row["escalation_reason"],
            numeric_mismatch_count=int(row["numeric_mismatch_count"]),
            claim_verdicts=json.loads(row["claim_verdicts_json"]),
            latency_ms=float(row["latency_ms"]),
            warnings=json.loads(row["warnings_json"]),
        )

    def query(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        action: Optional[str] = None,
        issuer: Optional[str] = None,
    ) -> List[AuditRecord]:
        clauses: List[str] = []
        params: List[Any] = []
        if action:
            clauses.append("action = ?")
            params.append(action)
        if issuer:
            clauses.append("issuer = ?")
            params.append(issuer)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM guardrail_audit_logs {where} "
            f"ORDER BY id DESC LIMIT ? OFFSET ?"
        )
        params.extend([max(1, min(limit, 500)), max(0, offset)])
        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def count(self, *, action: Optional[str] = None, issuer: Optional[str] = None) -> int:
        clauses: List[str] = []
        params: List[Any] = []
        if action:
            clauses.append("action = ?")
            params.append(action)
        if issuer:
            clauses.append("issuer = ?")
            params.append(issuer)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS n FROM guardrail_audit_logs {where}", params).fetchone()
        return int(row["n"]) if row else 0

    def get(self, audit_id: str) -> Optional[AuditRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM guardrail_audit_logs WHERE audit_id = ?", (audit_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None
