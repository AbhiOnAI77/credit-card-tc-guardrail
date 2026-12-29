"""Text normalization, abbreviation-aware sentence splitting, and multi-turn dialogue hygiene."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple, Union

from card_tc_guardrail.core.config import SUMMAC_MAX_RESP_SENTS, TASKS

# Sentence boundary regex preserving banking/legal/general abbreviations (Mr., Dr., U.S., N.A., Inc., P.O., etc.)
_SENT_SPLIT = re.compile(
    r"(?<=[.!?])"
    r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bProf\.)(?<!\bJr\.)(?<!\bSr\.)(?<!\bSt\.)(?<!\bvs\.)"
    r"(?<!\bInc\.)(?<!\bLtd\.)(?<!\bCorp\.)(?<!\bNo\.)(?<!\bSec\.)(?<!\bArt\.)(?<!\bEst\.)"
    r"(?<!\bU\.S\.)(?<!\bU\.K\.)(?<!\bN\.A\.)(?<!\bP\.O\.)(?<!\ba\.m\.)(?<!\bp\.m\.)"
    r"\s+(?=[A-Z0-9\"'(\$])"
)

# Fixes glued sentence endings like "29.99%.This" or "fee).Your" without breaking decimals or URLs
_GLUED = re.compile(r"(?<=[a-z0-9\)%])\.(?=[A-Z])")

_USER_PREFIXES = ("user:", "human:", "customer:", "cardmember:", "cardholder:", "client:")
_ASSISTANT_PREFIXES = ("assistant:", "bot:", "agent:", "ai:", "system:")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "for", "with", "by", "from", "as", "that", "this", "these", "those", "it",
    "its", "and", "or", "but", "not", "has", "have", "had", "do", "does", "did", "will",
    "would", "shall", "should", "can", "could", "may", "might", "you", "your", "we", "our",
    "us", "they", "their", "them", "if", "when", "then", "than", "any", "all", "each",
}


def clean_text(text: Any) -> str:
    """Normalize whitespace and repair glued period-to-capital boundaries."""
    raw = str(text or "")
    # Repair glued periods while preserving common abbreviations like U.S.A. or N.A.
    fixed = _GLUED.sub(". ", raw)
    return re.sub(r"\s+", " ", fixed).strip()


def split_sents(text: Any) -> List[str]:
    """Split text into sentences without breaking on abbreviations (Mr., Dr., U.S., N.A., Inc., ...)."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []
    sents = [s.strip() for s in _SENT_SPLIT.split(cleaned) if len(s.strip()) >= 3]
    return sents or [cleaned]


def content_tokens(text: Any) -> set[str]:
    """Extract lowercase alphanumeric non-stopword content tokens."""
    return {
        t
        for t in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(t) > 1 and t not in _STOPWORDS
    }


def normalize_dialogue(history: Any, max_user_facts_chars: int = 600) -> Tuple[str, str]:
    """Normalize a multi-turn transcript and extract ONLY user-stated facts.

    User/Customer/Human/Cardmember turns are merged into `user_facts` so the detector treats
    customer-provided facts (e.g., card tier, state of residence, balance) as trusted context.
    Prior Assistant/Bot turns are strictly excluded from `user_facts` to prevent hallucination
    snowballing across turns.
    """
    raw = str(history or "").strip()
    if not raw:
        return "", ""

    normalized_lines: List[str] = []
    user_turns: List[str] = []

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or ":" not in stripped:
            continue
        speaker_raw, utterance = stripped.split(":", 1)
        utterance = clean_text(utterance)
        if not utterance:
            continue
        speaker_key = speaker_raw.strip().lower() + ":"
        if speaker_key in _USER_PREFIXES:
            normalized_lines.append(f"User: {utterance}")
            user_turns.append(utterance)
        elif speaker_key in _ASSISTANT_PREFIXES:
            normalized_lines.append(f"Assistant: {utterance}")
        else:
            # Unknown speaker role is preserved in transcript as Assistant (never promoted to trusted user_facts)
            normalized_lines.append(f"Assistant: {utterance}")

    normalized_history = "\n".join(normalized_lines)
    user_facts = " ".join(user_turns)[:max_user_facts_chars].strip()
    return normalized_history, user_facts


def infer_task(question: str, response: str, history: str) -> str:
    """Infer task type ('dialogue', 'summary', 'qa', or 'open') matching training conventions."""
    if str(history or "").strip():
        return "dialogue"
    if not str(question or "").strip():
        return "summary"
    if len(split_sents(response)) <= 1 and len(str(response).split()) <= 30:
        return "qa"
    return "open"


def input_signals(example: Dict[str, Any]) -> Dict[str, float]:
    """Compute input metadata features (`has_history`: 1.0 if dialogue history is given else 0.0)."""
    return {"has_history": float(bool(str(example.get("history") or "").strip()))}


def make_example(
    response: str,
    reference: Union[str, Sequence[str], None] = None,
    question: str = "",
    task: str = "auto",
    history: str = "",
) -> Dict[str, Any]:
    """Build the canonical example dictionary consumed by all signal extractors.

    In dialogue mode, user-stated facts are appended as a trusted passage
    (`User-stated facts: ...`), while prior assistant turns are never injected into the
    reference passages.
    """
    resp = clean_text(response)
    q = str(question or "").strip()
    hist_raw = str(history or "").strip()

    if not resp:
        raise ValueError("the response is empty")

    refs = [reference] if isinstance(reference, str) else list(reference or [])
    passages = [clean_text(p) for p in refs if str(p or "").strip()]
    if not passages:
        raise ValueError(
            "a reference text is required: provide the T&C passages or policy clauses the response must be faithful to"
        )

    resolved_task = infer_task(q, resp, hist_raw) if task == "auto" else task
    if resolved_task not in TASKS:
        raise ValueError(f"task must be one of {TASKS} or 'auto', got {resolved_task!r}")

    normalized_history = hist_raw
    user_facts = ""
    if resolved_task == "dialogue" or hist_raw:
        normalized_history, user_facts = normalize_dialogue(hist_raw)
        if resolved_task == "dialogue":
            if not q:
                q = normalized_history
            if user_facts:
                passages = passages + [f"User-stated facts: {user_facts}"]

    if resolved_task == "summary" and not q:
        q = "Summarize the document."

    context = "\n".join(passages) if resolved_task == "dialogue" else "\n\n".join(passages)
    return {
        "task": resolved_task,
        "question": q,
        "history": normalized_history,
        "user_facts": user_facts,
        "context": context,
        "passages": passages,
        "response": resp,
    }


def whole_statement(example: Dict[str, Any]) -> str:
    """Rewrite a short QA answer as a self-contained statement."""
    return f'The answer to the question "{example["question"]}" is: {example["response"]}'


def user_query(example: Dict[str, Any]) -> str:
    """Extract the latest user turn in a dialogue, or the question otherwise."""
    if example["task"] == "dialogue":
        users = [
            line[6:]
            for line in str(example.get("history", "")).split("\n")
            if line.startswith("User: ")
        ]
        if users:
            return users[-1]
    return str(example.get("question") or "")


def response_sentences(example: Dict[str, Any]) -> List[str]:
    """Sentences evaluated by sentence-level signals (SummaC and Hybrid)."""
    sents = split_sents(example["response"])
    if example["task"] == "qa" and len(sents) <= 1 and str(example.get("question") or "").strip():
        return [whole_statement(example)]
    return sents[:SUMMAC_MAX_RESP_SENTS]


def context_sentences(example: Dict[str, Any], include_user_facts: bool = True) -> List[str]:
    """Flatten reference passages into sentences, optionally excluding user-stated facts."""
    out: List[str] = []
    for passage in example["passages"]:
        if not include_user_facts and passage.startswith("User-stated facts:"):
            continue
        out.extend(split_sents(passage))
    return out


def pick_top_sentences(sentences: List[str], response: str, k: int) -> List[str]:
    """Keep up to k context sentences sharing the most content tokens with the response (order preserved)."""
    if len(sentences) <= k:
        return list(sentences)
    resp_toks = content_tokens(response)
    scored = [(len(content_tokens(s) & resp_toks), -idx) for idx, s in enumerate(sentences)]
    keep = sorted(sorted(range(len(sentences)), key=lambda i: scored[i], reverse=True)[:k])
    return [sentences[i] for i in keep]


def claim_prompt(example: Dict[str, Any], chunk: str, chunked: bool) -> str:
    """Format the task-specific user prompt for LLM atomic claim extraction."""
    task = example["task"]
    if task == "qa":
        return (
            f"Question: {example['question']}\nAnswer: {example['response']}\n\n"
            "Extract the atomic claims made by the answer. Write each claim as a complete "
            "sentence that also says what the question is about."
        )
    part = "Part of the " if chunked else ""
    if task == "dialogue":
        return (
            f"Conversation so far:\n{str(example['history'])[-1500:]}\n\n"
            f"{part}Assistant's reply: {chunk}\n\n"
            "Extract the atomic claims made by the assistant's reply. Write each claim as a complete sentence "
            "that can be understood without the conversation."
        )
    if task == "summary":
        return (
            f"{'Part of a' if chunked else 'A'} summary of a document: {chunk}\n\n"
            "Extract the atomic claims made by this text. Write each claim as a complete sentence."
        )
    return (
        f"Question: {str(example['question'])[:600]}\n"
        f"{'Part of the answer' if chunked else 'Answer'}: {chunk}\n\n"
        "Extract the atomic factual claims made by this text. Write each claim as a complete sentence that "
        "can be understood on its own."
    )
