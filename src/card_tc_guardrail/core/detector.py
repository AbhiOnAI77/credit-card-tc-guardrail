"""CardTCGuardrailDetector: adaptive 3-mode hallucination detector + banking compliance policy."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from card_tc_guardrail.core.classifier import VerifiedClassifierBundle, load_verified_classifier
from card_tc_guardrail.core.config import (
    CASCADE_HIGH_DEFAULT,
    CASCADE_LOW_DEFAULT,
    COMPARABLE_BENCHMARKS,
    ESCALATION_GROUPS,
    FAST_GROUPS,
    GROUPS,
    INFERENCE_MODES,
    SIGNALS,
    THRESHOLDS,
)
from card_tc_guardrail.core.extractors import BaseSignalExtractor, LightweightCPUExtractor
from card_tc_guardrail.core.text_utils import input_signals, make_example
from card_tc_guardrail.domain.guardrail_policy import (
    COMPLIANCE_PROFILES,
    GuardrailDecision,
    evaluate_guardrail_policy,
)
from card_tc_guardrail.domain.numeric_audit import NumericAuditResult, audit_financial_numbers


@dataclass
class GuardrailVerdict:
    """Complete detection + financial compliance guardrail verdict for one chatbot response."""

    probability: float
    hallucinated: bool
    threshold: float
    task: str
    signals: Dict[str, float]
    decision: GuardrailDecision
    numeric_audit: NumericAuditResult
    mode_requested: str
    mode_executed: str
    escalated: bool
    fast_probability: Optional[float] = None
    stage_latencies: Dict[str, float] = field(default_factory=dict)
    claims: List[Dict[str, Any]] = field(default_factory=list)
    flagged_spans: List[Tuple[int, int, float]] = field(default_factory=list)
    sentences: List[Dict[str, Any]] = field(default_factory=list)
    contributions: List[Tuple[str, float, float]] = field(default_factory=list)
    reliability: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    seconds: float = 0.0
    response: str = ""
    backend: str = ""
    classifier_backend: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "probability": round(self.probability, 6),
            "hallucinated": self.hallucinated,
            "threshold": self.threshold,
            "task": self.task,
            "action": self.decision.action.value,
            "decision": self.decision.to_dict(),
            "numeric_audit": self.numeric_audit.to_dict(),
            "telemetry": {
                "mode_requested": self.mode_requested,
                "mode_executed": self.mode_executed,
                "escalated": self.escalated,
                "fast_probability": round(self.fast_probability, 6) if self.fast_probability is not None else None,
                "stage_latencies": {k: round(v, 6) for k, v in self.stage_latencies.items()},
                "total_seconds": round(self.seconds, 6),
                "extractor_backend": self.backend,
                "classifier_backend": self.classifier_backend,
            },
            "signals": {
                k: (None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 6))
                for k, v in self.signals.items()
            },
            "claims": self.claims,
            "flagged_spans": self.flagged_spans,
            "contributions": [
                {"signal": f, "effect": round(c, 6), "value": None if np.isnan(x) else round(x, 6)}
                for f, c, x in self.contributions
            ],
            "reliability": self.reliability,
            "warnings": self.warnings,
            "response": self.response,
        }


class CardTCGuardrailDetector:
    """Credit card T&C hallucination detector with adaptive 3-mode cascade execution.

    Modes:
      - `fast`: runs encoder-only groups (`summac` + `lettuce`).
      - `cascade`: runs `fast` first; if preliminary probability falls in `[cascade_low, cascade_high]`
        (default `[0.20, 0.80]`), escalates to run `claims` + `whole` + `hybrid` and re-scores.
      - `full`: runs all 5 signal families (`claims`, `whole`, `summac`, `hybrid`, `lettuce`).
    """

    def __init__(
        self,
        extractor: Optional[BaseSignalExtractor] = None,
        bundle: Optional[VerifiedClassifierBundle] = None,
        model_card_path: Optional[Path | str] = None,
        cascade_low: float = CASCADE_LOW_DEFAULT,
        cascade_high: float = CASCADE_HIGH_DEFAULT,
    ) -> None:
        if not (0.0 <= cascade_low <= cascade_high <= 1.0):
            raise ValueError(f"Invalid cascade band [{cascade_low}, {cascade_high}]")
        self.extractor: BaseSignalExtractor = extractor if extractor is not None else LightweightCPUExtractor()
        self.bundle: VerifiedClassifierBundle = (
            bundle if bundle is not None else load_verified_classifier(model_card_path)
        )
        self.cascade_low = cascade_low
        self.cascade_high = cascade_high

    @property
    def card(self) -> Dict[str, Any]:
        return self.bundle.card

    def _assemble_features(self, values: Dict[str, Any], ex: Dict[str, Any]) -> Dict[str, float]:
        feat: Dict[str, float] = {
            f: float(values[f]) if f in values and values[f] is not None else float("nan")
            for f in SIGNALS
        }
        feat.update(input_signals(ex))
        return feat

    @staticmethod
    def _fast_encoder_probability(features: Dict[str, float]) -> float:
        """Calibrated Stage-1 encoder-only hallucination probability from SummaC + LettuceDetect.

        Used by `fast` mode and as the gating score in `cascade` mode so Stage-1 decisions do
        not suffer from NaN-imputation bias on the 11 uncomputed LLM-dependent XGBoost features.
        """
        s_min = features.get("summac_min_support", float("nan"))
        s_mean = features.get("summac_mean_support", float("nan"))
        s_con = features.get("summac_max_contra", float("nan"))
        l_max = features.get("lettuce_max_prob", float("nan"))
        l_frac = features.get("lettuce_frac_flagged", float("nan"))

        s_min = 0.0 if math.isnan(s_min) else float(s_min)
        s_mean = 0.0 if math.isnan(s_mean) else float(s_mean)
        s_con = 0.0 if math.isnan(s_con) else float(s_con)
        l_max = 0.5 if math.isnan(l_max) else float(l_max)
        l_frac = 0.0 if math.isnan(l_frac) else float(l_frac)

        # Log-odds calibrated across encoder-only SummaC + LettuceDetect operating range
        logit = (
            -0.55
            - 2.20 * s_min
            - 0.70 * s_mean
            + 2.10 * s_con
            + 3.10 * (l_max - 0.50)
            + 1.60 * l_frac
        )
        logit = max(-12.0, min(12.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def check(
        self,
        response: str,
        reference: Union[str, Sequence[str], None] = None,
        question: str = "",
        task: str = "auto",
        history: str = "",
        mode: str = "cascade",
        profile: str = "standard",
        threshold: Optional[Union[str, float]] = None,
        issuer: Optional[str] = None,
        product: Optional[str] = None,
        include_fallback: bool = True,
        cascade_low: Optional[float] = None,
        cascade_high: Optional[float] = None,
    ) -> GuardrailVerdict:
        """Evaluate a credit card chatbot response against official T&C reference passages."""
        if mode not in INFERENCE_MODES:
            raise ValueError(f"mode must be one of {INFERENCE_MODES}, got {mode!r}")

        t_start = time.perf_counter()
        ex = make_example(response=response, reference=reference, question=question, task=task, history=history)

        c_low = self.cascade_low if cascade_low is None else float(cascade_low)
        c_high = self.cascade_high if cascade_high is None else float(cascade_high)

        stage_latencies: Dict[str, float] = {}
        merged_values: Dict[str, Any] = {}
        merged_errors: Dict[str, str] = {}
        merged_details: Dict[str, Any] = {}

        mode_executed = mode
        escalated = False
        fast_prob: Optional[float] = None

        if mode == "fast":
            t0 = time.perf_counter()
            res_fast = self.extractor.score(ex, groups=FAST_GROUPS)
            stage_latencies["stage1_fast"] = time.perf_counter() - t0
            merged_values.update(res_fast["values"])
            merged_errors.update(res_fast["errors"])
            merged_details.update(res_fast["details"])
            stage_latencies.update(res_fast["timings"])
            features = self._assemble_features(merged_values, ex)
            prob = self._fast_encoder_probability(features)
            fast_prob = prob
        elif mode == "cascade":
            t0 = time.perf_counter()
            res_fast = self.extractor.score(ex, groups=FAST_GROUPS)
            stage_latencies["stage1_fast"] = time.perf_counter() - t0
            merged_values.update(res_fast["values"])
            merged_errors.update(res_fast["errors"])
            merged_details.update(res_fast["details"])
            stage_latencies.update(res_fast["timings"])

            fast_features = self._assemble_features(merged_values, ex)
            fast_prob = self._fast_encoder_probability(fast_features)

            if c_low <= fast_prob <= c_high:
                escalated = True
                mode_executed = "full"
                t1 = time.perf_counter()
                res_full = self.extractor.score(ex, groups=ESCALATION_GROUPS)
                stage_latencies["stage2_escalation"] = time.perf_counter() - t1
                merged_values.update(res_full["values"])
                merged_errors.update(res_full["errors"])
                merged_details.update(res_full["details"])
                stage_latencies.update(res_full["timings"])
                features = self._assemble_features(merged_values, ex)
                prob = self.bundle.predict_probability(features)
            else:
                mode_executed = "fast"
                features = fast_features
                prob = fast_prob
        else:
            t0 = time.perf_counter()
            res_all = self.extractor.score(ex, groups=GROUPS)
            stage_latencies["full_extraction"] = time.perf_counter() - t0
            merged_values.update(res_all["values"])
            merged_errors.update(res_all["errors"])
            merged_details.update(res_all["details"])
            stage_latencies.update(res_all["timings"])
            features = self._assemble_features(merged_values, ex)
            prob = self.bundle.predict_probability(features)

        t_audit = time.perf_counter()
        numeric_audit = audit_financial_numbers(ex["response"], ex["context"])
        stage_latencies["numeric_audit"] = time.perf_counter() - t_audit

        # Resolve profile and optional explicit threshold
        resolved_profile = profile if profile in COMPLIANCE_PROFILES else "standard"
        custom_thr: Optional[float] = None
        if isinstance(threshold, str):
            if threshold in COMPLIANCE_PROFILES:
                resolved_profile = threshold
            elif threshold in THRESHOLDS:
                custom_thr = THRESHOLDS[threshold]
            else:
                raise ValueError(f"Unknown threshold name {threshold!r}")
        elif threshold is not None:
            custom_thr = float(threshold)

        decision = evaluate_guardrail_policy(
            probability=prob,
            profile_name=resolved_profile,
            numeric_audit=numeric_audit,
            custom_threshold=custom_thr,
            issuer=issuer,
            product=product,
            include_fallback=include_fallback,
        )

        contributions = self.bundle.feature_contributions(features)
        warnings = [f"{g} signals unavailable ({err})" for g, err in merged_errors.items()]

        per_ds = self.bundle.card.get("metrics", {}).get("test_per_dataset", {})
        reliability = {
            d: float(per_ds[d]["roc_auc"])
            for d in COMPARABLE_BENCHMARKS.get(ex["task"], [])
            if d in per_ds
        }

        total_seconds = time.perf_counter() - t_start
        return GuardrailVerdict(
            probability=prob,
            hallucinated=(decision.action.value == "BLOCK_AND_FALLBACK"),
            threshold=decision.block_threshold,
            task=ex["task"],
            signals=features,
            decision=decision,
            numeric_audit=numeric_audit,
            mode_requested=mode,
            mode_executed=mode_executed,
            escalated=escalated,
            fast_probability=fast_prob,
            stage_latencies=stage_latencies,
            claims=merged_details.get("claims", []),
            flagged_spans=merged_details.get("flagged_spans", []),
            sentences=merged_details.get("typed_sentences", merged_details.get("sentences", [])),
            contributions=contributions,
            reliability=reliability,
            warnings=warnings,
            seconds=total_seconds,
            response=ex["response"],
            backend=self.extractor.backend_name,
            classifier_backend=self.bundle.backend,
        )
