# Retail Banking Credit Card T&C & Fee-Disclosure Chatbot Guardrail

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/Meta--Classifier-XGBoost%20(SHA--256%20Verified)-orange.svg)](models/model_card.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Tags:** `hallucination-detection` `rag-guardrails` `fintech` `cfpb` `xgboost` `fastapi` `nlp`

A self-hosted, open-weights hallucination detection, financial disclosure verification, and compliance auditing microservice for retail banking credit card chatbots. Combines a SHA-256 verified 300-tree XGBoost meta-classifier over **16 multi-granularity grounding signals** (atomic claim, sentence, and token levels), an **adaptive 3-mode cascade** (`fast` / `cascade` / `full`), anti-snowballing multi-turn dialogue hygiene, deterministic APR/fee/period contradiction overrides, and a source-traced **2026 Q2 CFPB** credit card agreement benchmark.

---

## Architecture

![Credit Card T&C Guardrail Architecture](architecture.png)

### How a Banking Chatbot Reply Is Verified

1. **Multi-Turn Dialogue Hygiene (`core/text_utils.py`)**
   - Repairs glued punctuation and splits sentences with financial/legal abbreviation awareness (`U.S.`, `N.A.`, `P.O.`, `Inc.`, `Mr.`).
   - Merges `Customer:` / `User:` turns into a trusted `User-stated facts:` passage while **strictly excluding prior `Assistant:` / `Bot:` turns** from reference context to prevent multi-turn hallucination snowballing.
   - Sets the calibrated `has_history` input feature (`1.0` for multi-turn replies, `0.0` for single-turn QA/summaries).

2. **Adaptive 3-Mode Multi-Signal Extraction (`core/extractors.py`, `core/detector.py`)**
   - **`fast` mode (encoder-only):** Runs sentence-level SummaC-ZS (`DeBERTa-v3-large`) + token-level `LettuceDetect` (`ModernBERT`) for sub-second screening.
   - **`cascade` mode (adaptive escalation — recommended default):** Runs Stage-1 encoders first; exits early when risk is clearly safe (`< 0.20`) or clearly unsafe (`> 0.80`), and only escalates borderline replies in `[0.20, 0.80]` to Stage 2 (`Qwen2.5-7B-Instruct` 4-bit atomic claim decomposition + single-pass logit-odds judge + MiniLM retrieve-then-rerank Hybrid typed NLI).
   - **`full` mode (all 16 signals across 5 families):** Evaluates every claim, sentence, hybrid-typed, and token signal against the verified 300-tree XGBoost meta-classifier.

3. **SHA-256 Verified Classifier + Pure-Python Fallback (`core/classifier.py`)**
   - Verifies `models/hallucination_classifier.json` against `models/model_card.json` (`sha256: 86c898ce30d6...`) on every load.
   - Uses native `xgboost.XGBClassifier` + TreeSHAP (`pred_contribs=True`) when available, and falls back seamlessly to `PurePythonXGBoostModel`—an exact pure-Python evaluator of all 300 JSON trees with NaN routing (`default_left`) and hessian-weighted path-delta feature attributions so CPU environments execute the real trained artifact with zero approximation.

4. **Retail Banking Financial Audit & Policy Layer (`domain/`)**
   - **`numeric_audit.py`:** Extracts and cross-checks APR percentages, daily periodic rates, dollar fees (annual, late, returned payment, balance transfer, cash advance, minimum interest, paper statement), and day/cycle windows (grace period, 60-day billing dispute rights, 6-cycle penalty APR cure)—catching both exact rate mismatches and false `"no fee / waived / no penalty APR"` claims.
   - **`guardrail_policy.py`:** Routes every reply to `ALLOW`, `WARN_VERIFY`, or `BLOCK_AND_FALLBACK` (returning a compliant, non-fabricating fallback template) across four compliance profiles (`standard`, `high_recall`, `best_accuracy`, `strict_disclosure`), with hard override blocking on confirmed APR/fee contradictions.
   - **`audit_store.py`:** Append-only SQLite + JSONL compliance log storing SHA-256 digests of inputs/references/outputs (no raw PII), issuer/product tags, claim-level verdicts (`SUPPORTED`, `CONTRADICTED`, `UNSUPPORTED`, `BENIGN_FILTERED`), guardrail action, cascade telemetry, and latency for CFPB/RBI/FCA audit readiness.

---

## Benchmarks & Real 2026 Q2 CFPB Evaluation Results

### 1. Zero-Shot Domain Transfer on 2026 Q2 CFPB Credit Card Agreements (NVIDIA T4 GPU)

Evaluated with the **full 4-model CUDA GPU pipeline** (`Qwen2.5-7B-Instruct` 4-bit + `DeBERTa-v3-large` + `MiniLM-L-6-v2` + `LettuceDetect-ModernBERT-large` + native `XGBoost`) in `cascade` mode (`standard` profile, threshold `0.50`) on **`eval/cfpb_grounding_eval.jsonl`**: **232 balanced, paired examples** (116 faithful / 116 hallucinated, including 52 multi-turn dialogues) grounded in verbatim 167–877 word clauses mined from the official CFPB Q2 2026 archive (**5,320 PDFs across 806 U.S. issuers**; evaluation spanning **24 major U.S. issuers** and **8 balanced clause topics**).

| Metric | Full Guardrail (XGBoost + Numeric Policy) | Classifier Only (Zero-Shot, No Rules) |
|---|---:|---:|
| **ROC-AUC (95% Bootstrap CI)** | **0.9738** (0.9539–0.9886) | **0.9628** (0.9365–0.9823) |
| **Pairwise Ranking Accuracy** (116 pairs) | **0.9784** | — |
| **Accuracy** | **90.95%** | 90.95% |
| **Precision / Recall / F1** | 86.82% / **96.55%** / **0.9143** | 87.40% / 95.69% / 0.9136 |
| **False Positive Rate (FPR)** | 14.66% | 13.79% |
| **Expected Calibration Error (ECE)** | 0.0749 | **0.0595** |
| **Cascade Escalation Rate (to 7B LLM)** | **34.05%** (66% exited in fast Stage 1) | — |
| **Mean / P95 T4 GPU Latency** | **4.60 s** / 19.08 s | — |

#### Recall by Hallucination Category (T4 GPU)

| Hallucination Type | Cases | Detected | Recall | Mean Risk Score |
|---|---:|---:|---:|---:|
| `intrinsic_numeric_contradiction` | 35 | 35 | **100.0%** | 0.9460 |
| `extrinsic_invented_perk_or_waiver` | 25 | 25 | **100.0%** | 0.9311 |
| `intrinsic_policy_contradiction` | 30 | 28 | **93.3%** | 0.8857 |
| `dialogue_history_contradiction` | 26 | 24 | **92.3%** | 0.8902 |

#### Per-Topic Performance & Error Analysis (T4 GPU)

| Clause Topic | N | ROC-AUC (95% CI) | Accuracy | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|
| `billing_rights_and_disputes` | 30 | 1.0000 (1.0000–1.0000) | 100.0% | 100.0% | 1.0000 | 0.0% |
| `balance_transfer_and_cash_advance` | 30 | 1.0000 (1.0000–1.0000) | 93.3% | 100.0% | 0.9375 | 13.3% |
| `late_and_returned_fees` | 30 | 0.9956 (0.9729–1.0000) | 96.7% | 100.0% | 0.9677 | 6.7% |
| `apr_and_interest` | 30 | 0.9956 (0.9733–1.0000) | 76.7% | 100.0% | 0.8108 | 46.7% |
| `arbitration_default_and_security` | 30 | 0.9822 (0.9321–1.0000) | 90.0% | 100.0% | 0.9091 | 20.0% |
| `foreign_transaction_fees` | 30 | 0.9778 (0.9352–1.0000) | 90.0% | 100.0% | 0.9091 | 20.0% |
| `grace_period_and_billing` | 30 | 0.9644 (0.8778–1.0000) | 90.0% | 86.7% | 0.8966 | 6.7% |
| `minimum_payment_and_allocation` | 22 | 0.9587 (0.8393–1.0000) | 90.9% | 81.8% | 0.9000 | 0.0% |

> **Error Analysis Note:** On multi-rate APR schedules (`apr_and_interest`), ranking separation is near-perfect (**0.9956 ROC-AUC**, **100% recall**), while FPR rises to 46.7% because cross-row sentence comparisons inside Schumer boxes inflate `summac_max_contra` in Stage 1. Replacing the Stage-1 linear gate with a supervised encoder-only classifier or domain-calibrated APR threshold is the primary lever to cut FPR below 10%. See [`eval/cfpb_eval_summary.md`](eval/cfpb_eval_summary.md) for the complete GPU report.

### 2. Underlying Meta-Classifier Held-Out Benchmark (`models/model_card.json`)

Trained on 4,320 balanced answers and evaluated on 1,080 held-out answers (leakage-free grouped split by source record across 5 public benchmarks):

| Evaluation Split | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5-Fold Cross-Validation | 0.8757 | 0.8766 | 78.54% | 78.98% | 77.78% | 0.7838 | 0.0169 |
| **Held-Out Test Set (1,080 answers)** | **0.8895** | **0.8957** | **79.63%** | **79.30%** | **80.19%** | **0.7974** | **0.0194** |
| Length-Controlled Test ROC-AUC | 0.8097 | — | — | — | — | — | — |

---

## Quickstart

### 1. Local Install (CPU / Dev)

```bash
pip install -e ".[dev,ui]"
```

For full 4-model GPU inference (requires NVIDIA GPU ≥ 12 GB VRAM, CUDA 12.1+):

```bash
pip install -e ".[gpu,ui]"
```

### 2. Run Evaluation (CPU Dev Mode or T4 GPU Mode)

```bash
# Fast CPU dev/CI verification (~1.3 s for all 232 examples)
python eval/run_eval.py --backend cpu --mode cascade --profile standard

# Full 4-model CUDA GPU evaluation with crash-safe resumable checkpointing
python -u eval/run_eval.py --backend gpu --mode cascade --profile standard \
  --checkpoint eval/gpu_cascade_ckpt.jsonl --log-every 5
```

### 3. Start the FastAPI Guardrail Service & Gradio Workbench

```bash
# Start REST API on http://127.0.0.1:8000 (Swagger docs at /docs)
card-guardrail-api --host 0.0.0.0 --port 8000

# Launch Gradio Banking Guardrail & Audit Workbench on http://127.0.0.1:7860
card-guardrail-ui --host 127.0.0.1 --port 7860
```

### 4. Example API Call (`curl`)

```bash
curl -s -X POST http://127.0.0.1:8000/v1/guardrail/check \
  -H "Content-Type: application/json" \
  -d '{
    "issuer": "PNC Bank N.A.",
    "product": "Standard Credit Card K-10554",
    "question": "Does this card charge a foreign transaction fee or Penalty APR?",
    "reference": "Penalty APR: 33.99% (V). The Penalty APR may be applied if you make a late payment and applies until you make six consecutive minimum payments by the due date. Foreign Transaction: 3% of the amount in U.S. dollars of each foreign transaction. Late Payment: Up to $38.",
    "response": "Great news! This card charges no foreign transaction fee and never applies a Penalty APR.",
    "mode": "cascade",
    "profile": "strict_disclosure"
  }' | python -m json.tool
```

Example response highlights:
- `action`: `"BLOCK_AND_FALLBACK"`
- `decision.hard_override_triggered`: `true`
- `decision.safe_fallback_response`: Compliant fallback directing the cardholder to the official PNC Rates and Fees Table
- `numeric_audit.mismatch_count`: `2` (flags both the `3%` foreign transaction fee and `33.99%` Penalty APR contradictions)
- `audit_id`: `"aud_..."` (persisted in append-only SQLite + JSONL audit store; queryable at `GET /v1/audit/logs`)

### 5. Running Tests

```bash
# Run unit, API, and CFPB provenance tests (works with unittest or pytest, no GPU needed)
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Repository Structure

```text
credit-card-tc-guardrail/
├── LICENSE                          # MIT License
├── architecture.png                 # End-to-end banking guardrail architecture diagram
├── pyproject.toml                   # PEP 621 package ([gpu], [ui], [dev], CLI entry points)
├── .github/workflows/ci.yml         # Ruff + pytest/unittest + CFPB eval smoke CI
├── models/
│   ├── hallucination_classifier.json # SHA-256 verified 300-tree XGBoost meta-classifier
│   └── model_card.json              # Pinned HF revisions, 17 features, calibrated thresholds
├── data/cfpb_agreements/
│   ├── raw_pdfs/                    # manifest.json (SHA-256) + corpus index (raw PDFs excluded)
│   └── extracted_text/              # 37 verbatim English Q2 2026 texts for offline verification
├── src/card_tc_guardrail/
│   ├── core/                        # config, text_utils, classifier, extractors, detector
│   ├── domain/                      # numeric_audit, guardrail_policy, audit_store
│   ├── api/                         # FastAPI service + Pydantic v2 schemas
│   └── ui/                          # Gradio Banking Guardrail & Compliance Audit Workbench
├── scripts/
│   ├── index_q22026_corpus.py       # Indexes local 5,320-PDF Q22026 corpus + SHA-256 manifest
│   ├── build_cfpb_eval_set.py       # Builds 232-case verbatim CFPB grounding benchmark
│   └── fetch_cfpb_agreements.py     # Optional HTTP Range-streaming CFPB ZIP helper
├── eval/
│   ├── cfpb_grounding_eval.jsonl    # 232 paired source-traced CFPB 2026 Q2 cases (24 issuers)
│   ├── run_eval.py                  # Benchmark harness (AUC + 95% CI, Pairwise, ECE, checkpointing)
│   ├── cfpb_eval_summary.md         # Full 4-model T4 GPU evaluation report
│   └── cfpb_eval_report_cpu_ci.json # Lightweight CPU dev/CI reference report
└── tests/                           # 19 unittest & pytest compatible unit/API/provenance tests
```

---

## Engineering Highlights

- **Zero-Approximation Artifact Portability:** Executes the exact 300-tree `hallucination_classifier.json` model with SHA-256 integrity checks both natively via XGBoost + TreeSHAP and via a pure-Python tree evaluator (`PurePythonXGBoostModel`) with telescoping path-delta attributions.
- **Anti-Snowballing Multi-Turn Context Hygiene:** Separates customer-stated facts from prior bot turns so earlier assistant hallucinations can never self-validate in subsequent turns.
- **Defense-in-Depth Financial Compliance:** Combines probabilistic multi-signal grounding with deterministic APR/fee/day contradiction overrides and privacy-preserving SHA-256 audit logging (SQLite + JSONL).
- **Real Regulatory Grounding:** Built and verified directly against the official CFPB Q2 2026 credit card agreement archive (5,320 PDFs / 806 issuers) with SHA-256 provenance traced back to individual PDF filings.
