"""Core hallucination detection engine: config, text normalization, classifier, extractors, and detector."""

from card_tc_guardrail.core.classifier import (
    PurePythonXGBoostModel,
    VerifiedClassifierBundle,
    load_verified_classifier,
    sha256_of,
)
from card_tc_guardrail.core.config import (
    CASCADE_HIGH_DEFAULT,
    CASCADE_LOW_DEFAULT,
    FEATURE_ORDER,
    INFERENCE_MODES,
    SIGNAL_GROUPS,
    SIGNAL_LABELS,
    SIGNAL_MODELS,
    SIGNALS,
    TASKS,
    THRESHOLDS,
    GuardrailConfig,
)
from card_tc_guardrail.core.detector import CardTCGuardrailDetector, GuardrailVerdict
from card_tc_guardrail.core.extractors import (
    BaseSignalExtractor,
    GPUSignalExtractor,
    LightweightCPUExtractor,
)
from card_tc_guardrail.core.text_utils import (
    clean_text,
    content_tokens,
    infer_task,
    input_signals,
    make_example,
    normalize_dialogue,
    split_sents,
)

__all__ = [
    "BaseSignalExtractor",
    "CASCADE_HIGH_DEFAULT",
    "CASCADE_LOW_DEFAULT",
    "CardTCGuardrailDetector",
    "FEATURE_ORDER",
    "GPUSignalExtractor",
    "GuardrailConfig",
    "GuardrailVerdict",
    "INFERENCE_MODES",
    "LightweightCPUExtractor",
    "PurePythonXGBoostModel",
    "SIGNAL_GROUPS",
    "SIGNAL_LABELS",
    "SIGNAL_MODELS",
    "SIGNALS",
    "TASKS",
    "THRESHOLDS",
    "VerifiedClassifierBundle",
    "clean_text",
    "content_tokens",
    "infer_task",
    "input_signals",
    "load_verified_classifier",
    "make_example",
    "normalize_dialogue",
    "sha256_of",
    "split_sents",
]
