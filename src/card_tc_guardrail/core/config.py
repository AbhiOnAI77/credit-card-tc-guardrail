"""Configuration, pinned Hugging Face revisions, feature schema, thresholds, and prompts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_CARD_PATH = DEFAULT_MODELS_DIR / "model_card.json"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "hallucination_classifier.json"

# Pinned Hugging Face model checkpoints matching models/model_card.json
SIGNAL_MODELS: Dict[str, Tuple[str, str]] = {
    "llm": (
        "Qwen/Qwen2.5-7B-Instruct",
        "a09a35458c702b33eeacc393d103063234e8bc28",
    ),
    "nli": (
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
    ),
    "reranker": (
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
    "token_detector": (
        "KRLabsOrg/lettucedect-large-modernbert-en-v1",
        "22296c700ef0ba4ab3e5c9afffa0185caaf61e52",
    ),
}

# Five independent signal families producing the 16 detection signals
SIGNAL_GROUPS: Dict[str, List[str]] = {
    "claims": [
        "nli_entail_min",
        "nli_entail_mean",
        "nli_neutral_max",
        "nli_contra_max",
        "frac_not_entailed",
        "judge_claim_max",
        "judge_claim_mean",
    ],
    "whole": [
        "judge_whole_answer",
    ],
    "summac": [
        "summac_min_support",
        "summac_mean_support",
        "summac_max_contra",
    ],
    "hybrid": [
        "hyb_unsupported_factual",
        "hyb_entity_unsupported",
        "hyb_max_neutral_factual",
    ],
    "lettuce": [
        "lettuce_max_prob",
        "lettuce_frac_flagged",
    ],
}

SIGNALS: List[str] = [feat for group in SIGNAL_GROUPS.values() for feat in group]
INPUT_SIGNALS: List[str] = ["has_history"]

# Exact 17-feature order expected by hallucination_classifier.json
FEATURE_ORDER: List[str] = SIGNALS + INPUT_SIGNALS

GROUPS: Tuple[str, ...] = tuple(SIGNAL_GROUPS.keys())
FAST_GROUPS: Tuple[str, ...] = ("summac", "lettuce")
ESCALATION_GROUPS: Tuple[str, ...] = ("claims", "whole", "hybrid")

GROUP_MODELS: Dict[str, Tuple[str, ...]] = {
    "claims": ("llm", "nli"),
    "whole": ("llm",),
    "summac": ("nli",),
    "hybrid": ("llm", "nli"),
    "lettuce": ("token_detector",),
}

TASKS: Tuple[str, ...] = ("qa", "dialogue", "summary", "open")
INFERENCE_MODES: Tuple[str, ...] = ("fast", "cascade", "full")

# Calibrated operating thresholds from model_card.json
THRESHOLDS: Dict[str, float] = {
    "standard": 0.50,
    "high_recall": 0.38,
    "best_accuracy": 0.55,
    "strict_disclosure": 0.35,
}

CASCADE_LOW_DEFAULT: float = 0.20
CASCADE_HIGH_DEFAULT: float = 0.80

SIGNAL_LABELS: Dict[str, str] = {
    "nli_entail_min": "NLI: support of the weakest claim",
    "nli_entail_mean": "NLI: average claim support",
    "nli_neutral_max": "NLI: claim the reference does not mention",
    "nli_contra_max": "NLI: claim the reference contradicts",
    "frac_not_entailed": "NLI: share of unsupported claims",
    "judge_claim_max": "LLM judge: most doubtful claim",
    "judge_claim_mean": "LLM judge: average claim doubt",
    "judge_whole_answer": "LLM judge: whole response",
    "summac_min_support": "SummaC: weakest sentence support",
    "summac_mean_support": "SummaC: average sentence support",
    "summac_max_contra": "SummaC: strongest contradiction",
    "hyb_unsupported_factual": "Hybrid: unsupported factual content",
    "hyb_entity_unsupported": "Hybrid: unsupported specific facts",
    "hyb_max_neutral_factual": "Hybrid: unmentioned factual sentence",
    "lettuce_max_prob": "LettuceDetect: most suspicious span",
    "lettuce_frac_flagged": "LettuceDetect: share of flagged tokens",
    "has_history": "Input: multi-turn conversation reply",
}

COMPARABLE_BENCHMARKS: Dict[str, List[str]] = {
    "qa": ["halueval_qa", "truthfulqa"],
    "dialogue": ["halueval_dialogue"],
    "summary": ["halueval_summarization"],
    "open": ["expertqa"],
}

# Inference token/sentence budgets matching the calibrated training pipeline
CLAIM_MAX_NEW_TOKENS = 512
CHUNK_MAX_NEW_TOKENS = 400
MAX_CLAIM_SENTENCES = 20
MAX_CLAIMS = 40
JUDGE_BATCH_SIZE = 8
JUDGE_TOKENS_PER_BATCH = 8000
JUDGE_MAX_CONTEXT_TOKENS = 3500
NLI_WINDOW_TOKENS = 380
SUMMAC_MAX_CTX_SENTS = 60
SUMMAC_MAX_RESP_SENTS = 20
HYB_MAX_CTX_SENTS = 200
LETTUCE_MAX_LENGTH = 4096

# Exact prompts used during signal extraction
DECOMPOSER_PROMPT = """
You are a precise factual claim extractor preparing hypotheses for an NLI verifier.
Decompose the user's text into a JSON list of ALL standalone, atomic factual claims.

Rules:
- Split every compound sentence, conjunction, date, and location into separate single-fact strings.
- Replace all pronouns ("he", "it", "they", "the company") with explicit entity names.
- Ignore conversational filler ("Sure!", "Here is...").
- Extract EVERY fact present in the text—do not stop after the first fact.

Example Input:
"Sure! Apple was founded by Steve Jobs in 1976 and is headquartered in Cupertino, California."

Example Output:
{"claims": ["Apple was founded by Steve Jobs.", "Apple was founded in 1976.", "Apple is headquartered in Cupertino, California."]}
"""

JUDGE_PROMPT = (
    "Context: {context}\n\n"
    "Sentence: {sentence}\n\n"
    "Is the sentence supported by the context above? Answer Yes or No:"
)

JUDGE_PROMPT_RESPONSE = (
    "Context: {context}\n\n"
    "Response: {sentence}\n\n"
    "Is everything in the response supported by the context above? Answer Yes or No:"
)

TYPE_PROMPT = (
    "Classify the sentence below, taken from an AI assistant's response.\n"
    "A = a factual statement that names a specific person, place, organization, number or date\n"
    "B = a factual statement without such specific details\n"
    "C = conversational text, a greeting or a question\n"
    "D = an opinion, a suggestion or advice\n\n"
    "User question: {question}\n"
    "Sentence: {sentence}\n\n"
    "Answer with one letter (A, B, C or D):"
)

LETTUCE_QA = (
    "Briefly answer the following question:\n{question}\n"
    "Bear in mind that your response should be strictly based on the following {n} passages:\n{context}\n"
    'In case the passages do not contain the necessary information to answer the question, please reply '
    'with: "Unable to answer based on given passages."\noutput:'
)

LETTUCE_SUMMARY = "Summarize the following text:\n{context}\noutput:"


@dataclass
class GuardrailConfig:
    """Runtime configuration for the Credit Card T&C Guardrail detector."""

    model_card_path: Path = field(default_factory=lambda: DEFAULT_MODEL_CARD_PATH)
    default_mode: str = "cascade"
    default_profile: str = "standard"
    cascade_low: float = CASCADE_LOW_DEFAULT
    cascade_high: float = CASCADE_HIGH_DEFAULT
    enable_numeric_audit: bool = True
    device: str = "cpu"
    signal_models: Dict[str, Tuple[str, str]] = field(default_factory=lambda: dict(SIGNAL_MODELS))

    def validate(self) -> None:
        if self.default_mode not in INFERENCE_MODES:
            raise ValueError(f"default_mode must be one of {INFERENCE_MODES}, got {self.default_mode!r}")
        if not (0.0 <= self.cascade_low <= self.cascade_high <= 1.0):
            raise ValueError(
                f"cascade bounds must satisfy 0 <= cascade_low <= cascade_high <= 1, "
                f"got [{self.cascade_low}, {self.cascade_high}]"
            )
