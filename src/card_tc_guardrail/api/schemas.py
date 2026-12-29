"""Pydantic v2 request and response schemas for the Credit Card T&C Guardrail API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field


class GuardrailCheckRequest(BaseModel):
    response: str = Field(..., min_length=1, description="Draft chatbot reply to verify.")
    reference: Union[str, List[str]] = Field(
        ..., description="Retrieved official credit card T&C clause(s) or Rates & Fees passage(s)."
    )
    question: str = Field(default="", description="Customer question (optional for summary/dialogue).")
    history: str = Field(
        default="",
        description="Optional multi-turn transcript ('User: ...\\nAssistant: ...'). Only User turns are added to trusted context.",
    )
    task: Literal["auto", "qa", "dialogue", "summary", "open"] = Field(default="auto")
    mode: Literal["fast", "cascade", "full"] = Field(
        default="cascade",
        description="Execution mode: 'fast' (encoders only), 'cascade' (adaptive escalation), or 'full' (all 16 signals).",
    )
    profile: Literal["standard", "high_recall", "best_accuracy", "strict_disclosure"] = Field(
        default="standard",
        description="Banking compliance policy profile.",
    )
    threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Optional explicit probability override threshold."
    )
    issuer: Optional[str] = Field(default=None, description="Card issuer tag for compliance audit trail.")
    product: Optional[str] = Field(default=None, description="Card product tag for compliance audit trail.")
    include_fallback: bool = Field(
        default=True, description="Include compliant safe-fallback response when action is BLOCK_AND_FALLBACK."
    )
    log_audit: bool = Field(default=True, description="Persist SHA-256 hashed verdict record to audit store.")


class ClaimVerdictSchema(BaseModel):
    claim: str
    verdict: str
    entailment: float
    neutral: float
    contradiction: float
    judge_not_supported: float


class NumericFindingSchema(BaseModel):
    status: str
    category: str
    kind: str
    claimed_value: str
    reference_values: List[str]
    claim_text: str
    explanation: str


class NumericAuditSchema(BaseModel):
    has_mismatch: bool
    has_unsupported_number: bool
    match_count: int
    mismatch_count: int
    unsupported_count: int
    summary: str
    findings: List[NumericFindingSchema]


class GuardrailDecisionSchema(BaseModel):
    action: Literal["ALLOW", "WARN_VERIFY", "BLOCK_AND_FALLBACK"]
    profile: str
    block_threshold: float
    warn_threshold: float
    escalation_reason: Optional[str] = None
    hard_override_triggered: bool
    safe_fallback_response: Optional[str] = None


class TelemetrySchema(BaseModel):
    mode_requested: str
    mode_executed: str
    escalated: bool
    fast_probability: Optional[float] = None
    stage_latencies: Dict[str, float]
    total_seconds: float
    extractor_backend: str
    classifier_backend: str


class SignalContributionSchema(BaseModel):
    signal: str
    effect: float
    value: Optional[float] = None


class GuardrailCheckResponse(BaseModel):
    audit_id: Optional[str] = None
    probability: float
    hallucinated: bool
    threshold: float
    task: str
    action: Literal["ALLOW", "WARN_VERIFY", "BLOCK_AND_FALLBACK"]
    decision: GuardrailDecisionSchema
    numeric_audit: NumericAuditSchema
    telemetry: TelemetrySchema
    claims: List[ClaimVerdictSchema]
    contributions: List[SignalContributionSchema]
    signals: Dict[str, Optional[float]]
    reliability: Dict[str, float]
    warnings: List[str]


class BatchAuditItem(BaseModel):
    item_id: Optional[str] = None
    response: str = Field(..., min_length=1)
    reference: Union[str, List[str]]
    question: str = ""
    history: str = ""
    task: Literal["auto", "qa", "dialogue", "summary", "open"] = "auto"
    issuer: Optional[str] = None
    product: Optional[str] = None


class BatchAuditRequest(BaseModel):
    items: List[BatchAuditItem] = Field(..., min_length=1, max_length=200)
    mode: Literal["fast", "cascade", "full"] = "cascade"
    profile: Literal["standard", "high_recall", "best_accuracy", "strict_disclosure"] = "standard"
    include_fallback: bool = True
    log_audit: bool = True


class BatchAuditItemResult(BaseModel):
    item_id: str
    audit_id: Optional[str] = None
    probability: float
    action: Literal["ALLOW", "WARN_VERIFY", "BLOCK_AND_FALLBACK"]
    hallucinated: bool
    mode_executed: str
    escalated: bool
    numeric_mismatch_count: int
    escalation_reason: Optional[str] = None
    safe_fallback_response: Optional[str] = None
    latency_ms: float


class BatchAuditResponse(BaseModel):
    total: int
    allow_count: int
    warn_count: int
    block_count: int
    escalation_rate: float
    mean_latency_ms: float
    results: List[BatchAuditItemResult]


class AuditLogsResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    extractor_backend: str
    classifier_backend: str
    model_sha256: str
    audit_log_count: int
