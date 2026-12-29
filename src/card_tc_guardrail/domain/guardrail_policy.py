"""Retail banking guardrail decision policy (ALLOW / WARN_VERIFY / BLOCK_AND_FALLBACK)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

from card_tc_guardrail.domain.numeric_audit import NumericAuditResult


class GuardrailAction(str, Enum):
    ALLOW = "ALLOW"
    WARN_VERIFY = "WARN_VERIFY"
    BLOCK_AND_FALLBACK = "BLOCK_AND_FALLBACK"


@dataclass(frozen=True)
class ComplianceProfile:
    name: str
    warn_threshold: float
    block_threshold: float
    hard_override_on_numeric_mismatch: bool = True
    block_on_unsupported_number: bool = False
    description: str = ""


COMPLIANCE_PROFILES: Dict[str, ComplianceProfile] = {
    "standard": ComplianceProfile(
        name="standard",
        warn_threshold=0.38,
        block_threshold=0.50,
        hard_override_on_numeric_mismatch=True,
        block_on_unsupported_number=False,
        description="Balanced consumer banking guardrail (threshold 0.50, warn >= 0.38, hard APR/fee contradiction block).",
    ),
    "high_recall": ComplianceProfile(
        name="high_recall",
        warn_threshold=0.28,
        block_threshold=0.38,
        hard_override_on_numeric_mismatch=True,
        block_on_unsupported_number=False,
        description="High-recall compliance screening (threshold 0.38, warn >= 0.28) to minimize missed hallucinations.",
    ),
    "best_accuracy": ComplianceProfile(
        name="best_accuracy",
        warn_threshold=0.42,
        block_threshold=0.55,
        hard_override_on_numeric_mismatch=True,
        block_on_unsupported_number=False,
        description="Accuracy-optimized operating point (threshold 0.55, warn >= 0.42).",
    ),
    "strict_disclosure": ComplianceProfile(
        name="strict_disclosure",
        warn_threshold=0.22,
        block_threshold=0.35,
        hard_override_on_numeric_mismatch=True,
        block_on_unsupported_number=True,
        description="Regulated fee/APR disclosure mode (threshold 0.35, blocks any contradicted or unsupported numeric claim).",
    ),
}


@dataclass
class GuardrailDecision:
    action: GuardrailAction
    profile: str
    block_threshold: float
    warn_threshold: float
    escalation_reason: Optional[str]
    hard_override_triggered: bool
    safe_fallback_response: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "action": self.action.value,
            "profile": self.profile,
            "block_threshold": self.block_threshold,
            "warn_threshold": self.warn_threshold,
            "escalation_reason": self.escalation_reason,
            "hard_override_triggered": self.hard_override_triggered,
            "safe_fallback_response": self.safe_fallback_response,
        }


def render_safe_fallback(
    issuer: Optional[str] = None,
    product: Optional[str] = None,
    reason: Optional[str] = None,
) -> str:
    """Generate a compliant, non-fabricating banking fallback message."""
    card_label = "your credit card account"
    if issuer and product:
        card_label = f"your {issuer} {product} account"
    elif product:
        card_label = f"your {product} account"
    elif issuer:
        card_label = f"your {issuer} credit card account"

    detail = (
        " I cannot verify the exact APR, fee, or policy terms in the draft answer against the official agreement."
        if reason
        else ""
    )
    return (
        f"For accurate rates, fees, and terms for {card_label}, please review the official Rates and Fees Table "
        f"in your Cardmember Agreement or contact Customer Service using the number on the back of your card."
        f"{detail}"
    )


def evaluate_guardrail_policy(
    probability: float,
    profile_name: str = "standard",
    numeric_audit: Optional[NumericAuditResult] = None,
    custom_threshold: Optional[float] = None,
    issuer: Optional[str] = None,
    product: Optional[str] = None,
    include_fallback: bool = True,
) -> GuardrailDecision:
    """Route a scored chatbot response to ALLOW, WARN_VERIFY, or BLOCK_AND_FALLBACK."""
    if profile_name not in COMPLIANCE_PROFILES:
        raise ValueError(
            f"Unknown compliance profile {profile_name!r}; choose from {sorted(COMPLIANCE_PROFILES)}"
        )

    profile = COMPLIANCE_PROFILES[profile_name]
    block_thr = float(custom_threshold) if custom_threshold is not None else profile.block_threshold
    warn_thr = min(profile.warn_threshold, max(0.0, block_thr - 0.10))

    # 1. Hard compliance override: confirmed numeric/rate/fee contradiction
    if (
        numeric_audit is not None
        and profile.hard_override_on_numeric_mismatch
        and numeric_audit.has_mismatch
    ):
        first = next(
            (f for f in numeric_audit.findings if f.status in ("MISMATCH", "POLICY_NEGATION_MISMATCH")),
            None,
        )
        reason = (
            f"Hard financial contradiction override: {first.explanation}"
            if first
            else "Hard financial contradiction override: APR/fee/period mismatch detected."
        )
        return GuardrailDecision(
            action=GuardrailAction.BLOCK_AND_FALLBACK,
            profile=profile.name,
            block_threshold=block_thr,
            warn_threshold=warn_thr,
            escalation_reason=reason,
            hard_override_triggered=True,
            safe_fallback_response=render_safe_fallback(issuer, product, reason) if include_fallback else None,
        )

    # 2. Strict disclosure override: unsupported numeric claims
    if (
        numeric_audit is not None
        and profile.block_on_unsupported_number
        and numeric_audit.has_unsupported_number
    ):
        first = next((f for f in numeric_audit.findings if f.status == "UNSUPPORTED_NUMBER"), None)
        reason = (
            f"Strict disclosure policy: {first.explanation}"
            if first
            else "Strict disclosure policy: unsupported numeric value in response."
        )
        return GuardrailDecision(
            action=GuardrailAction.BLOCK_AND_FALLBACK,
            profile=profile.name,
            block_threshold=block_thr,
            warn_threshold=warn_thr,
            escalation_reason=reason,
            hard_override_triggered=True,
            safe_fallback_response=render_safe_fallback(issuer, product, reason) if include_fallback else None,
        )

    # 3. Calibrated probability threshold routing
    if probability >= block_thr:
        reason = (
            f"Calibrated hallucination probability {probability:.3f} meets/exceeds "
            f"block threshold {block_thr:.2f} ({profile.name})."
        )
        return GuardrailDecision(
            action=GuardrailAction.BLOCK_AND_FALLBACK,
            profile=profile.name,
            block_threshold=block_thr,
            warn_threshold=warn_thr,
            escalation_reason=reason,
            hard_override_triggered=False,
            safe_fallback_response=render_safe_fallback(issuer, product, reason) if include_fallback else None,
        )

    if probability >= warn_thr or (numeric_audit is not None and numeric_audit.has_unsupported_number):
        if probability >= warn_thr:
            reason = (
                f"Borderline hallucination risk {probability:.3f} within review band "
                f"[{warn_thr:.2f}, {block_thr:.2f}); verify against Cardmember Agreement."
            )
        else:
            reason = "Response contains an unverified numeric disclosure; verify before release."
        return GuardrailDecision(
            action=GuardrailAction.WARN_VERIFY,
            profile=profile.name,
            block_threshold=block_thr,
            warn_threshold=warn_thr,
            escalation_reason=reason,
            hard_override_triggered=False,
            safe_fallback_response=None,
        )

    return GuardrailDecision(
        action=GuardrailAction.ALLOW,
        profile=profile.name,
        block_threshold=block_thr,
        warn_threshold=warn_thr,
        escalation_reason=None,
        hard_override_triggered=False,
        safe_fallback_response=None,
    )
