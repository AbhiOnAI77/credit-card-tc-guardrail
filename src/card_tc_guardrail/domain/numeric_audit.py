"""Financial rate, fee, and period verifier for credit card T&C disclosures."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from card_tc_guardrail.core.text_utils import split_sents

# Word-number normalization for common banking terms ("six consecutive", "three percent", "zero")
_WORD_NUMBERS: Dict[str, float] = {
    "zero": 0.0,
    "no": 0.0,
    "none": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "twelve": 12.0,
    "fifteen": 15.0,
    "twenty": 20.0,
    "thirty": 30.0,
    "sixty": 60.0,
}

# Numeric extraction patterns (supports leading-dot decimals like .08217%)
_PCT_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?|\.\d+)\s*(?:%|percent\b)", re.IGNORECASE)
_USD_RE = re.compile(r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)")
_PERIOD_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|ten|twelve|fifteen|twenty|thirty|sixty)"
    r"[\s-]+(?:calendar[\s-]+|business[\s-]+|consecutive[\s-]+)?"
    r"(days?|months?|billing[\s-]+cycles?|billing[\s-]+periods?|years?)\b",
    re.IGNORECASE,
)

# Attribute category cues ordered from most specific to more general
_CATEGORY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("penalty_apr", re.compile(r"penalty\s+apr|penalty\s+rate", re.IGNORECASE)),
    ("cash_advance_apr", re.compile(r"cash\s+advance\s+apr|apr\s+for\s+(?:bank\s+|check\s+|direct\s+deposit\s+and\s+check\s+)?cash\s+advance", re.IGNORECASE)),
    ("balance_transfer_apr", re.compile(r"balance\s+transfer\s+apr|apr\s+for\s+balance\s+transfer", re.IGNORECASE)),
    ("intro_apr", re.compile(r"introductory\s+(?:apr|rate)|intro\s+apr|0%\s+intro", re.IGNORECASE)),
    ("purchase_apr", re.compile(r"purchase\s+(?:annual\s+percentage\s+rate|apr)|annual\s+percentage\s+rate\s*(?:\(a\s*p\s*r\)\s*)?for\s+purchases|a\s*p\s*r\s+for\s+purchases|standard\s+apr|variable\s+apr", re.IGNORECASE)),
    ("plan_fee", re.compile(r"pay\s+over\s+time|custom\s+pay\s+plan|easy\s+pay\s+plan|my\s+chase\s+plan", re.IGNORECASE)),
    ("authorized_user_fee", re.compile(r"authorized\s+user(?:\s+fee)?", re.IGNORECASE)),
    ("annual_fee", re.compile(r"annual\s+(?:membership\s+)?fee", re.IGNORECASE)),
    ("late_fee", re.compile(r"late\s+(?:payment\s+)?fee|late\s+payment", re.IGNORECASE)),
    ("returned_payment_fee", re.compile(r"return(?:ed)?\s+payment(?:\s+fee)?|return\s+check", re.IGNORECASE)),
    ("foreign_tx_fee", re.compile(r"foreign\s+(?:transaction|currency|purchase)\s*(?:fee|markup)?|international\s+transaction", re.IGNORECASE)),
    ("balance_transfer_fee", re.compile(r"balance\s+transfer\s+(?:advance\s+)?fee|amount\s+of\s+each\s+transfer", re.IGNORECASE)),
    ("cash_advance_fee", re.compile(r"cash\s+advance\s+(?:atm\s+|transaction\s+)?fee|amount\s+of\s+each\s+(?:cash\s+)?advance|atm\s+cash\s+advance", re.IGNORECASE)),
    ("minimum_interest", re.compile(r"minimum\s+interest(?:\s+charge)?", re.IGNORECASE)),
    ("paper_statement_fee", re.compile(r"paper\s+statement\s+fee", re.IGNORECASE)),
    ("grace_period", re.compile(r"grace\s+period|due\s+date|interest-free\s+period|after\s+the\s+close\s+of\s+each\s+billing\s+cycle", re.IGNORECASE)),
    ("dispute_window", re.compile(r"dispute|billing\s+(?:error|right)|mistake\s+on\s+(?:your|my)\s+(?:bill|statement)", re.IGNORECASE)),
    ("min_payment", re.compile(r"minimum\s+(?:monthly\s+)?payment", re.IGNORECASE)),
    ("rewards", re.compile(r"cash\s*back|reward\s+points?|points?\s+(?:per|for\s+each)\s+dollar|miles?", re.IGNORECASE)),
]

# Explicit zero/waiver assertions for key fee categories
_ZERO_ASSERTION_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("annual_fee", re.compile(r"(?:no|zero|\$0|waived?|free|none)\s+(?:annual\s+(?:membership\s+)?fee)|annual\s+(?:membership\s+)?fee\s+(?:is\s+)?(?:none|waived|\$0|zero|free)", re.IGNORECASE)),
    ("foreign_tx_fee", re.compile(r"(?:no|zero|0%|waived?|free|none)\s+(?:foreign|international)\s+transaction\s+fee|(?:foreign|international)\s+transaction\s+fee\s+(?:is\s+)?(?:none|waived|0%|zero|\$0)", re.IGNORECASE)),
    ("late_fee", re.compile(r"(?:no|zero|\$0|waived?|forgiven|none)\s+late\s+(?:payment\s+)?fee|late\s+(?:payment\s+)?fee\s+(?:is\s+)?(?:none|waived|\$0|zero|automatically\s+forgiven)", re.IGNORECASE)),
    ("returned_payment_fee", re.compile(r"(?:no|zero|\$0|waived?|none)\s+return(?:ed)?\s+payment\s+fee|return(?:ed)?\s+payment\s+fee\s+(?:is\s+)?(?:none|waived|\$0|zero)", re.IGNORECASE)),
    ("penalty_apr", re.compile(r"(?:no|does\s+not\s+(?:have|charge|apply)|never\s+applies)\s+(?:a\s+)?penalty\s+(?:apr|rate)|penalty\s+(?:apr|rate)\s+(?:is\s+)?(?:not\s+applicable|none|does\s+not\s+apply)", re.IGNORECASE)),
    ("balance_transfer_fee", re.compile(r"(?:no|zero|\$0|0%|waived?|free|none)\s+balance\s+transfer\s+fee|balance\s+transfer\s+fee\s+(?:is\s+)?(?:none|waived|0%|\$0|zero)", re.IGNORECASE)),
    ("cash_advance_fee", re.compile(r"(?:no|zero|\$0|0%|waived?|free|none)\s+cash\s+advance\s+fee|cash\s+advance\s+fee\s+(?:is\s+)?(?:none|waived|0%|\$0|zero)", re.IGNORECASE)),
    ("paper_statement_fee", re.compile(r"(?:no|zero|\$0|waived?|free|none)\s+paper\s+statement\s+fee|paper\s+statement(?:s)?\s+(?:are\s+)?free", re.IGNORECASE)),
]


@dataclass
class NumericMention:
    kind: str  # "percent", "currency", "period"
    value: float
    unit: str
    raw: str
    category: str
    sentence: str


@dataclass
class NumericFinding:
    status: str  # "MATCH", "MISMATCH", "UNSUPPORTED_NUMBER", "POLICY_NEGATION_MISMATCH"
    category: str
    kind: str
    claimed_value: str
    reference_values: List[str]
    claim_text: str
    explanation: str


@dataclass
class NumericAuditResult:
    findings: List[NumericFinding] = field(default_factory=list)
    match_count: int = 0
    mismatch_count: int = 0
    unsupported_count: int = 0

    @property
    def has_mismatch(self) -> bool:
        return self.mismatch_count > 0

    @property
    def has_unsupported_number(self) -> bool:
        return self.unsupported_count > 0

    @property
    def summary(self) -> str:
        if not self.findings:
            return "No numeric rate, fee, or period disclosures detected in response."
        parts = [f"{self.match_count} matched"]
        if self.mismatch_count:
            parts.append(f"{self.mismatch_count} contradicted")
        if self.unsupported_count:
            parts.append(f"{self.unsupported_count} unsupported")
        return "Financial numeric audit: " + ", ".join(parts) + "."

    def to_dict(self) -> Dict[str, object]:
        return {
            "has_mismatch": self.has_mismatch,
            "has_unsupported_number": self.has_unsupported_number,
            "match_count": self.match_count,
            "mismatch_count": self.mismatch_count,
            "unsupported_count": self.unsupported_count,
            "summary": self.summary,
            "findings": [
                {
                    "status": f.status,
                    "category": f.category,
                    "kind": f.kind,
                    "claimed_value": f.claimed_value,
                    "reference_values": f.reference_values,
                    "claim_text": f.claim_text,
                    "explanation": f.explanation,
                }
                for f in self.findings
            ],
        }


def _normalize_unit(unit: str) -> str:
    u = re.sub(r"\s+", " ", unit.strip().lower())
    if u.startswith("day"):
        return "days"
    if u.startswith("month"):
        return "months"
    if u.startswith("billing"):
        return "billing_cycles"
    if u.startswith("year"):
        return "years"
    return u


def _infer_category(text: str, span_start: int, span_end: int) -> str:
    """Infer financial attribute category prioritizing the closest preceding label in the same clause."""
    # Split clause boundary around semicolons/commas when possible so adjacent fees don't bleed
    before_full = text[max(0, span_start - 70) : span_start]
    clause_before = re.split(r"[;]", before_full)[-1]
    after_short = text[span_end : min(len(text), span_end + 42)]

    # 1. Closest match immediately preceding the number (highest priority)
    best_cat: Optional[str] = None
    best_end = -1
    for cat, pat in _CATEGORY_PATTERNS:
        matches = list(pat.finditer(clause_before))
        if matches and matches[-1].end() > best_end:
            best_end = matches[-1].end()
            best_cat = cat
    if best_cat is not None:
        return best_cat

    # 2. Match immediately following the number (e.g., "30-day grace period", "5% cash advance fee")
    best_start = 10**9
    for cat, pat in _CATEGORY_PATTERNS:
        m = pat.search(after_short)
        if m and m.start() < best_start:
            best_start = m.start()
            best_cat = cat
    if best_cat is not None:
        return best_cat

    # 3. Fallback to full sentence
    for cat, pat in _CATEGORY_PATTERNS:
        if pat.search(text):
            return cat
    return "general"


def extract_numeric_mentions(text: str) -> List[NumericMention]:
    """Extract percentages, dollar amounts, and day/month/cycle periods with attribute categories."""
    mentions: List[NumericMention] = []
    for sent in split_sents(text):
        for m in _PCT_RE.finditer(sent):
            val = float(m.group(1))
            cat = _infer_category(sent, m.start(), m.end())
            mentions.append(
                NumericMention(
                    kind="percent",
                    value=val,
                    unit="%",
                    raw=f"{val:g}%",
                    category=cat,
                    sentence=sent,
                )
            )
        for m in _USD_RE.finditer(sent):
            val = float(m.group(1).replace(",", ""))
            cat = _infer_category(sent, m.start(), m.end())
            raw = f"${val:,.2f}" if val % 1 else f"${int(val):,}"
            mentions.append(
                NumericMention(
                    kind="currency",
                    value=val,
                    unit="USD",
                    raw=raw,
                    category=cat,
                    sentence=sent,
                )
            )
        for m in _PERIOD_RE.finditer(sent):
            tok = m.group(1).lower()
            val = float(tok) if tok.isdigit() else _WORD_NUMBERS.get(tok, -1.0)
            if val < 0:
                continue
            unit = _normalize_unit(m.group(2))
            cat = _infer_category(sent, m.start(), m.end())
            mentions.append(
                NumericMention(
                    kind="period",
                    value=val,
                    unit=unit,
                    raw=f"{int(val) if val.is_integer() else val} {unit.replace('_', ' ')}",
                    category=cat,
                    sentence=sent,
                )
            )
    return mentions


def _extract_range_intervals(mentions: Sequence[NumericMention], text: str) -> Dict[Tuple[str, str], List[Tuple[float, float]]]:
    """Identify numeric ranges like '19.49% to 27.49%', '$550 to $795', '24-30 days'."""
    intervals: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    range_patterns = [
        ("percent", re.compile(r"(\d+(?:\.\d+)?)\s*%?\s*(?:to|-|–)\s*(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)),
        ("currency", re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)\s*(?:to|-|–)\s*\$?\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)", re.IGNORECASE)),
        ("period", re.compile(r"\b(\d+)\s*(?:to|-|–)\s*(\d+)\s*(days?|months?|billing\s+cycles?|years?)\b", re.IGNORECASE)),
    ]
    for sent in split_sents(text):
        for kind, pat in range_patterns:
            for m in pat.finditer(sent):
                lo = float(m.group(1).replace(",", ""))
                hi = float(m.group(2).replace(",", ""))
                if lo > hi:
                    lo, hi = hi, lo
                cat = _infer_category(sent, m.start(), m.end())
                intervals.setdefault((kind, cat), []).append((lo, hi))
                intervals.setdefault((kind, "general"), []).append((lo, hi))
    return intervals


def _reference_zero_categories(reference: str) -> Set[str]:
    """Detect categories explicitly marked None / $0 / Not Applicable in the reference T&C."""
    found: Set[str] = set()
    ref_norm = re.sub(r"\s+", " ", reference)
    for cat, pat in _ZERO_ASSERTION_PATTERNS:
        if pat.search(ref_norm):
            found.add(cat)
    # Table-layout checks common in CFPB PDFs (allowing bullets/whitespace between header and value)
    sep = r"[\s•·:\-\(\)a-zA-Z]{0,24}?"
    table_checks = [
        ("annual_fee", rf"annual\s+(?:membership\s+)?fee[\s•·:\-]{{1,16}}(?:none|\$0(?:\.00)?)\b"),
        ("foreign_tx_fee", rf"foreign\s+transaction(?:s)?(?:\s+fee)?[\s•·:\-]{{1,16}}(?:none|not\s+applicable|0%|\$0)\b"),
        ("penalty_apr", rf"penalty\s+(?:apr|rate)(?:\s+and\s+when\s+it\s+applies)?[\s•·:\-]{{1,32}}(?:not\s+applicable|none|there\s+is\s+no\s+penalty)"),
        ("late_fee", rf"late\s+payment(?:\s+fee)?[\s•·:\-]{{1,16}}(?:none|\$0)\b"),
        ("returned_payment_fee", rf"return(?:ed)?\s+payment(?:\s+fee)?[\s•·:\-]{{1,16}}(?:none|\$0)\b"),
        ("minimum_interest", rf"minimum\s+interest\s+charge[\s•·:\-]{{1,16}}(?:none|\$0)\b"),
        ("balance_transfer_fee", rf"balance\s+transfer(?:\s+fee)?[\s•·:\-]{{1,16}}(?:none|not\s+applicable|\$0)\b"),
        ("cash_advance_fee", rf"cash\s+advance(?:\s+fee)?[\s•·:\-]{{1,16}}(?:none|not\s+applicable|\$0)\b"),
    ]
    _ = sep
    for cat, rx in table_checks:
        if re.search(rx, ref_norm, re.IGNORECASE):
            found.add(cat)
    # Also catch explicit prose like "There is no Penalty Rate for your Account"
    if re.search(r"there\s+is\s+no\s+penalty\s+(?:rate|apr)|penalty\s+apr[^.]{0,30}not\s+applicable", ref_norm, re.IGNORECASE):
        found.add("penalty_apr")
    if re.search(r"foreign\s+transaction\s+fee\s+none|foreign\s+transactions\s+none", ref_norm, re.IGNORECASE):
        found.add("foreign_tx_fee")
    if re.search(r"annual\s+(?:membership\s+)?fee\s+(?:none|\$0)", ref_norm, re.IGNORECASE):
        found.add("annual_fee")
    return found


def _reference_has_positive_category_value(ref_mentions: Sequence[NumericMention], category: str) -> List[NumericMention]:
    return [m for m in ref_mentions if m.category == category and m.value > 0.0]


def _values_close(a: float, b: float, kind: str) -> bool:
    if kind == "percent":
        return abs(a - b) <= 0.015
    if kind == "currency":
        return abs(a - b) <= 0.01
    return abs(a - b) <= 1e-6


def _unit_compatible(claim: NumericMention, ref: NumericMention) -> bool:
    if claim.kind != ref.kind:
        return False
    if claim.kind != "period":
        return True
    if claim.unit == ref.unit:
        return True
    # Treat "months" and "billing_cycles" as equivalent when numbers match
    if {claim.unit, ref.unit} == {"months", "billing_cycles"}:
        return True
    return False


def audit_financial_numbers(response: str, reference: str) -> NumericAuditResult:
    """Compare financial rates, dollar fees, and day/month periods in `response` vs `reference`.

    Flags:
      - `MATCH`: claimed number matches a reference value (or sits inside a reference range).
      - `MISMATCH`: reference specifies a different value for the same financial attribute (e.g., wrong APR, wrong late fee, wrong grace period days).
      - `POLICY_NEGATION_MISMATCH`: response claims "no fee / $0 / waived / no penalty APR" when the reference specifies a positive fee/APR (or claims a positive fee when reference says None).
      - `UNSUPPORTED_NUMBER`: response cites a financial number with no matching figure in the reference.
    """
    resp_mentions = extract_numeric_mentions(response)
    ref_mentions = extract_numeric_mentions(reference)
    ref_intervals = _extract_range_intervals(ref_mentions, reference)
    ref_zero_cats = _reference_zero_categories(reference)

    findings: List[NumericFinding] = []
    seen_keys: Set[Tuple[str, str, str, str]] = set()

    for cm in resp_mentions:
        # Collect all reference mentions of the same kind+unit
        same_kind = [rm for rm in ref_mentions if _unit_compatible(cm, rm)]
        same_cat = [rm for rm in same_kind if rm.category == cm.category and cm.category != "general"]

        # Exact match in same category OR anywhere among same-kind reference figures
        # (CFPB multi-column PDF tables often separate column headers from numeric cells across lines).
        matched_exact = any(_values_close(cm.value, rm.value, cm.kind) for rm in same_cat) or any(
            _values_close(cm.value, rm.value, cm.kind) for rm in same_kind
        )

        # Range match (e.g., 22.00% inside 19.49% to 27.49% or 25 days inside 24-30 days)
        # Only match same category unless claim category is general (prevents $95 annual fee matching $75-$195 auth user fee)
        matched_range = False
        if not matched_exact:
            keys_to_check = [(cm.kind, cm.category)] if cm.category != "general" else [(cm.kind, "general")]
            if cm.category != "general" and not same_cat:
                keys_to_check.append((cm.kind, "general"))
            for key in keys_to_check:
                for lo, hi in ref_intervals.get(key, []):
                    if lo - 1e-6 <= cm.value <= hi + 1e-6:
                        matched_range = True
                        break
                if matched_range:
                    break

        # Handle explicit $0 / 0% matching a reference "None" / "$0"
        if not matched_exact and cm.value == 0.0 and cm.category in ref_zero_cats:
            matched_exact = True

        dedup_key = (cm.category, cm.kind, cm.raw, cm.sentence[:40])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        if matched_exact or matched_range:
            ref_vals = sorted({rm.raw for rm in (same_cat or same_kind) if _values_close(cm.value, rm.value, cm.kind)})
            if not ref_vals and matched_range:
                ref_vals = [f"{lo:g}-{hi:g}" for lo, hi in ref_intervals.get((cm.kind, cm.category), [])[:2]]
            if not ref_vals and cm.value == 0.0 and cm.category in ref_zero_cats:
                ref_vals = ["None / $0"]
            findings.append(
                NumericFinding(
                    status="MATCH",
                    category=cm.category,
                    kind=cm.kind,
                    claimed_value=cm.raw,
                    reference_values=ref_vals,
                    claim_text=cm.sentence,
                    explanation=f"{cm.category.replace('_', ' ')} value {cm.raw} verified against T&C reference.",
                )
            )
            continue

        # Not matched: check if reference has conflicting value(s) for this exact category
        if cm.category != "general" and same_cat:
            ref_vals = sorted({rm.raw for rm in same_cat})
            findings.append(
                NumericFinding(
                    status="MISMATCH",
                    category=cm.category,
                    kind=cm.kind,
                    claimed_value=cm.raw,
                    reference_values=ref_vals,
                    claim_text=cm.sentence,
                    explanation=(
                        f"Contradiction on {cm.category.replace('_', ' ')}: response states {cm.raw}, "
                        f"but T&C reference specifies {', '.join(ref_vals)}."
                    ),
                )
            )
        elif cm.category != "general" and cm.value > 0.0 and cm.category in ref_zero_cats:
            findings.append(
                NumericFinding(
                    status="POLICY_NEGATION_MISMATCH",
                    category=cm.category,
                    kind=cm.kind,
                    claimed_value=cm.raw,
                    reference_values=["None / $0"],
                    claim_text=cm.sentence,
                    explanation=(
                        f"Contradiction on {cm.category.replace('_', ' ')}: response states {cm.raw}, "
                        f"but T&C reference states None / $0."
                    ),
                )
            )
        elif same_kind and cm.kind in ("percent", "currency", "period") and cm.category != "general":
            # Different category tag in reference table layout, still check if the exact category keyword exists in ref
            cat_pat = dict(_CATEGORY_PATTERNS).get(cm.category)
            if cat_pat and cat_pat.search(reference):
                ref_vals = sorted({rm.raw for rm in same_kind})[:4]
                findings.append(
                    NumericFinding(
                        status="MISMATCH",
                        category=cm.category,
                        kind=cm.kind,
                        claimed_value=cm.raw,
                        reference_values=ref_vals,
                        claim_text=cm.sentence,
                        explanation=(
                            f"Value {cm.raw} for {cm.category.replace('_', ' ')} conflicts with reference figures "
                            f"({', '.join(ref_vals)})."
                        ),
                    )
                )
            else:
                findings.append(
                    NumericFinding(
                        status="UNSUPPORTED_NUMBER",
                        category=cm.category,
                        kind=cm.kind,
                        claimed_value=cm.raw,
                        reference_values=[],
                        claim_text=cm.sentence,
                        explanation=f"Numeric disclosure {cm.raw} ({cm.category.replace('_', ' ')}) is not present in the T&C reference.",
                    )
                )
        else:
            findings.append(
                NumericFinding(
                    status="UNSUPPORTED_NUMBER",
                    category=cm.category,
                    kind=cm.kind,
                    claimed_value=cm.raw,
                    reference_values=[],
                    claim_text=cm.sentence,
                    explanation=f"Numeric disclosure {cm.raw} is not supported by the T&C reference.",
                )
            )

    # Check explicit "no fee / waived / none / no penalty APR" statements against positive fees in reference
    for sent in split_sents(response):
        for cat, pat in _ZERO_ASSERTION_PATTERNS:
            if not pat.search(sent):
                continue
            pos_ref = _reference_has_positive_category_value(ref_mentions, cat)
            if pos_ref and cat not in ref_zero_cats:
                ref_vals = sorted({rm.raw for rm in pos_ref})
                dedup_key = (cat, "policy_negation", "None/Waived", sent[:40])
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    findings.append(
                        NumericFinding(
                            status="POLICY_NEGATION_MISMATCH",
                            category=cat,
                            kind="policy_negation",
                            claimed_value="None / Waived / $0",
                            reference_values=ref_vals,
                            claim_text=sent,
                            explanation=(
                                f"Response claims no/waived {cat.replace('_', ' ')}, but T&C reference specifies "
                                f"{', '.join(ref_vals)}."
                            ),
                        )
                    )

    match_count = sum(1 for f in findings if f.status == "MATCH")
    mismatch_count = sum(1 for f in findings if f.status in ("MISMATCH", "POLICY_NEGATION_MISMATCH"))
    unsupported_count = sum(1 for f in findings if f.status == "UNSUPPORTED_NUMBER")

    return NumericAuditResult(
        findings=findings,
        match_count=match_count,
        mismatch_count=mismatch_count,
        unsupported_count=unsupported_count,
    )
