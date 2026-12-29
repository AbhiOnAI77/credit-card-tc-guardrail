"""Retail Banking Credit Card T&C & Fee-Disclosure Chatbot Guardrail."""

from card_tc_guardrail.core.config import (
    FEATURE_ORDER,
    INFERENCE_MODES,
    SIGNAL_GROUPS,
    SIGNAL_MODELS,
    SIGNALS,
    THRESHOLDS,
)
from card_tc_guardrail.core.detector import CardTCGuardrailDetector, GuardrailVerdict

__all__ = [
    "CardTCGuardrailDetector",
    "GuardrailVerdict",
    "FEATURE_ORDER",
    "INFERENCE_MODES",
    "SIGNAL_GROUPS",
    "SIGNAL_MODELS",
    "SIGNALS",
    "THRESHOLDS",
]

__version__ = "0.1.0"
