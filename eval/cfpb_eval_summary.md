# 2026 Q2 CFPB Credit Card Grounding Evaluation Summary

> **Execution Mode:** `FULL 4-MODEL CUDA GPU PIPELINE`

- **Dataset**: `eval/cfpb_grounding_eval.jsonl` (232 examples: 116 faithful, 116 hallucinated across 116 paired clauses from **24 U.S. issuers**)
- **Backend / Mode / Profile**: `gpu_4model` + `xgboost` | mode=`cascade` | profile=`standard` (threshold `0.50`)
- **Model SHA-256**: `86c898ce30d64cb2e21ebb54b703acbd95eddbdc8ac4e55f646413e3d0ece342`

## Overall Guardrail Metrics

| Metric | Full Guardrail (XGBoost + Numeric Policy) | Classifier Only (No Numeric Override) |
|---|---:|---:|
| ROC-AUC (95% Bootstrap CI) | 0.9738 (0.9539–0.9886) | 0.9628 (0.9365–0.9823) |
| Pairwise Ranking Accuracy | 0.9784 | — |
| Accuracy | 0.9095 | 0.9095 |
| Precision | 0.8682 | 0.8740 |
| Recall | 0.9655 | 0.9569 |
| F1 Score | 0.9143 | 0.9136 |
| False Positive Rate (FPR) | 0.1466 | 0.1379 |
| Expected Calibration Error (ECE) | 0.0749 | 0.0595 |
| Cascade Escalation Rate | 34.05% | — |
| Mean / P95 Latency | 4602.54 ms / 19076.73 ms | — |

## Recall by Hallucination Type

| Hallucination Type | Cases | Detected | Recall | Mean Risk Score |
|---|---:|---:|---:|---:|
| `dialogue_history_contradiction` | 26 | 24 | 0.9231 | 0.8902 |
| `extrinsic_invented_perk_or_waiver` | 25 | 25 | 1.0000 | 0.9311 |
| `intrinsic_numeric_contradiction` | 35 | 35 | 1.0000 | 0.9460 |
| `intrinsic_policy_contradiction` | 30 | 28 | 0.9333 | 0.8857 |

## Per-Topic Metrics

| Clause Topic | N | ROC-AUC (95% CI) | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `apr_and_interest` | 30 | 0.9956 (0.9733–1.0000) | 0.7667 | 0.6818 | 1.0000 | 0.8108 | 0.4667 |
| `arbitration_default_and_security` | 30 | 0.9822 (0.9321–1.0000) | 0.9000 | 0.8333 | 1.0000 | 0.9091 | 0.2000 |
| `balance_transfer_and_cash_advance` | 30 | 1.0000 (1.0000–1.0000) | 0.9333 | 0.8824 | 1.0000 | 0.9375 | 0.1333 |
| `billing_rights_and_disputes` | 30 | 1.0000 (1.0000–1.0000) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `foreign_transaction_fees` | 30 | 0.9778 (0.9352–1.0000) | 0.9000 | 0.8333 | 1.0000 | 0.9091 | 0.2000 |
| `grace_period_and_billing` | 30 | 0.9644 (0.8778–1.0000) | 0.9000 | 0.9286 | 0.8667 | 0.8966 | 0.0667 |
| `late_and_returned_fees` | 30 | 0.9956 (0.9729–1.0000) | 0.9667 | 0.9375 | 1.0000 | 0.9677 | 0.0667 |
| `minimum_payment_and_allocation` | 22 | 0.9587 (0.8393–1.0000) | 0.9091 | 1.0000 | 0.8182 | 0.9000 | 0.0000 |
