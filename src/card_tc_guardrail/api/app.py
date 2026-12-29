"""FastAPI application for real-time credit card T&C guardrail checks and compliance auditing."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query

from card_tc_guardrail.api.schemas import (
    AuditLogsResponse,
    BatchAuditItemResult,
    BatchAuditRequest,
    BatchAuditResponse,
    GuardrailCheckRequest,
    GuardrailCheckResponse,
    HealthResponse,
)
from card_tc_guardrail.core.config import PROJECT_ROOT
from card_tc_guardrail.core.detector import CardTCGuardrailDetector
from card_tc_guardrail.core.extractors import BaseSignalExtractor, LightweightCPUExtractor
from card_tc_guardrail.domain.audit_store import ComplianceAuditStore


def _build_default_extractor() -> BaseSignalExtractor:
    backend = os.environ.get("CARD_GUARDRAIL_BACKEND", "cpu").strip().lower()
    if backend == "gpu":
        from card_tc_guardrail.core.extractors import GPUSignalExtractor

        device = os.environ.get("CARD_GUARDRAIL_DEVICE", "cuda:0")
        load_llm = os.environ.get("CARD_GUARDRAIL_LOAD_LLM", "1") not in ("0", "false", "False")
        return GPUSignalExtractor(device=device, load_llm=load_llm)
    return LightweightCPUExtractor()


def create_app(
    detector: Optional[CardTCGuardrailDetector] = None,
    audit_store: Optional[ComplianceAuditStore] = None,
) -> FastAPI:
    """Create and configure the FastAPI guardrail service."""
    det = detector if detector is not None else CardTCGuardrailDetector(extractor=_build_default_extractor())
    default_db = Path(
        os.environ.get(
            "CARD_GUARDRAIL_AUDIT_DB",
            str(PROJECT_ROOT / "audit_logs" / "guardrail_audit.db"),
        )
    )
    store = audit_store if audit_store is not None else ComplianceAuditStore(db_path=default_db)

    application = FastAPI(
        title="Retail Banking Credit Card T&C Guardrail API",
        version="0.1.0",
        description=(
            "Multi-signal hallucination detection and financial disclosure compliance guardrail "
            "for retail credit card chatbots (CFPB T&C grounding, numeric APR/fee verification, "
            "adaptive fast/cascade/full execution, and append-only SHA-256 audit logging)."
        ),
    )
    application.state.detector = det
    application.state.audit_store = store

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            extractor_backend=det.extractor.backend_name,
            classifier_backend=det.bundle.backend,
            model_sha256=det.bundle.sha256,
            audit_log_count=store.count(),
        )

    @application.get("/v1/model-card", tags=["system"])
    def get_model_card() -> Dict[str, Any]:
        return {
            **det.card,
            "runtime": {
                "extractor_backend": det.extractor.backend_name,
                "classifier_backend": det.bundle.backend,
                "sha256_verified": True,
                "cascade_band": [det.cascade_low, det.cascade_high],
            },
        }

    @application.post("/v1/guardrail/check", response_model=GuardrailCheckResponse, tags=["guardrail"])
    def check_guardrail(req: GuardrailCheckRequest) -> GuardrailCheckResponse:
        try:
            verdict = det.check(
                response=req.response,
                reference=req.reference,
                question=req.question,
                task=req.task,
                history=req.history,
                mode=req.mode,
                profile=req.profile,
                threshold=req.threshold,
                issuer=req.issuer,
                product=req.product,
                include_fallback=req.include_fallback,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        audit_id: Optional[str] = None
        if req.log_audit:
            ref_text = req.reference if isinstance(req.reference, str) else "\n\n".join(req.reference)
            rec = store.record(
                question=req.question,
                history=req.history,
                reference=ref_text,
                response=req.response,
                verdict=verdict,
                issuer=req.issuer or "unspecified",
                product=req.product or "unspecified",
            )
            audit_id = rec.audit_id

        payload = verdict.to_dict()
        payload["audit_id"] = audit_id
        return GuardrailCheckResponse(**payload)

    @application.post("/v1/audit/batch", response_model=BatchAuditResponse, tags=["audit"])
    def audit_batch(req: BatchAuditRequest) -> BatchAuditResponse:
        results = []
        allow_n = warn_n = block_n = esc_n = 0
        latencies = []

        for idx, item in enumerate(req.items):
            item_id = item.item_id or f"item_{idx + 1:03d}"
            try:
                verdict = det.check(
                    response=item.response,
                    reference=item.reference,
                    question=item.question,
                    task=item.task,
                    history=item.history,
                    mode=req.mode,
                    profile=req.profile,
                    issuer=item.issuer,
                    product=item.product,
                    include_fallback=req.include_fallback,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"{item_id}: {exc}") from exc

            audit_id: Optional[str] = None
            if req.log_audit:
                ref_text = item.reference if isinstance(item.reference, str) else "\n\n".join(item.reference)
                rec = store.record(
                    question=item.question,
                    history=item.history,
                    reference=ref_text,
                    response=item.response,
                    verdict=verdict,
                    issuer=item.issuer or "unspecified",
                    product=item.product or "unspecified",
                )
                audit_id = rec.audit_id

            action = verdict.decision.action.value
            if action == "ALLOW":
                allow_n += 1
            elif action == "WARN_VERIFY":
                warn_n += 1
            else:
                block_n += 1
            if verdict.escalated:
                esc_n += 1
            lat_ms = round(verdict.seconds * 1000.0, 2)
            latencies.append(lat_ms)

            results.append(
                BatchAuditItemResult(
                    item_id=item_id,
                    audit_id=audit_id,
                    probability=round(verdict.probability, 6),
                    action=action,
                    hallucinated=verdict.hallucinated,
                    mode_executed=verdict.mode_executed,
                    escalated=verdict.escalated,
                    numeric_mismatch_count=verdict.numeric_audit.mismatch_count,
                    escalation_reason=verdict.decision.escalation_reason,
                    safe_fallback_response=verdict.decision.safe_fallback_response,
                    latency_ms=lat_ms,
                )
            )

        total = len(results)
        return BatchAuditResponse(
            total=total,
            allow_count=allow_n,
            warn_count=warn_n,
            block_count=block_n,
            escalation_rate=round(esc_n / max(1, total), 4),
            mean_latency_ms=round(sum(latencies) / max(1, total), 2),
            results=results,
        )

    @application.get("/v1/audit/logs", response_model=AuditLogsResponse, tags=["audit"])
    def list_audit_logs(
        limit: int = Query(default=25, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        action: Optional[str] = Query(default=None),
        issuer: Optional[str] = Query(default=None),
    ) -> AuditLogsResponse:
        rows = store.query(limit=limit, offset=offset, action=action, issuer=issuer)
        total = store.count(action=action, issuer=issuer)
        return AuditLogsResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[r.to_dict() for r in rows],
        )

    return application


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the Credit Card T&C Guardrail FastAPI server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    uvicorn.run("card_tc_guardrail.api.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
