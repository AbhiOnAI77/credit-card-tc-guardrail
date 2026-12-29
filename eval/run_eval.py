#!/usr/bin/env python3
"""Evaluate the Credit Card T&C Guardrail on the 2026 Q2 CFPB Grounding Eval Set.

Computes:
  - ROC-AUC with 95% bootstrap confidence intervals, Accuracy, Precision, Recall, F1, FPR, ECE
  - Pairwise Ranking Accuracy (fraction of paired clauses where P(hallucinated) > P(faithful))
  - Pure classifier vs. full guardrail (with financial numeric hard-override) comparison
  - Per-topic, per-hallucination-type, and per-issuer breakdowns
  - Adaptive cascade escalation rate and mean / p95 latency telemetry

Supports live progress/ETA output, `--max-examples` smoke tests, and resumable `--checkpoint`
JSONL persistence so long Colab/Kaggle GPU runs never lose completed examples.

Writes `eval/cfpb_eval_report.json` and `eval/cfpb_eval_summary.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from card_tc_guardrail.core.detector import CardTCGuardrailDetector  # noqa: E402
from card_tc_guardrail.core.extractors import BaseSignalExtractor, LightweightCPUExtractor  # noqa: E402
from card_tc_guardrail.domain.guardrail_policy import COMPLIANCE_PROFILES  # noqa: E402

DEFAULT_EVAL_PATH = PROJECT_ROOT / "eval" / "cfpb_grounding_eval.jsonl"
DEFAULT_REPORT_JSON = PROJECT_ROOT / "eval" / "cfpb_eval_report.json"
DEFAULT_SUMMARY_MD = PROJECT_ROOT / "eval" / "cfpb_eval_summary.md"


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across equally spaced probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    """95% percentile bootstrap confidence interval for ROC-AUC."""
    if len(y_true) < 4 or len(np.unique(y_true)) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    n = len(y_true)
    aucs: List[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_b = y_true[idx]
        if len(np.unique(yt_b)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt_b, y_prob[idx])))
    if not aucs:
        return None, None
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def compute_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    y_pred: Sequence[int],
    with_ci: bool = False,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    yh = np.asarray(y_pred, dtype=int)

    tn = int(np.sum((yt == 0) & (yh == 0)))
    fp = int(np.sum((yt == 0) & (yh == 1)))
    fn = int(np.sum((yt == 1) & (yh == 0)))
    tp = int(np.sum((yt == 1) & (yh == 1)))
    fpr = fp / max(1, fp + tn)

    auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else float("nan")
    out: Dict[str, Any] = {
        "n": int(len(yt)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
        "accuracy": round(float(accuracy_score(yt, yh)), 4),
        "precision": round(float(precision_score(yt, yh, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yh, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yh, zero_division=0)), 4),
        "fpr": round(float(fpr), 4),
        "ece": round(compute_ece(yt, yp), 4),
    }
    if with_ci:
        ci_lo, ci_hi = bootstrap_auc_ci(yt, yp)
        out["roc_auc_ci95_low"] = ci_lo
        out["roc_auc_ci95_high"] = ci_hi
    return out


def _resolve_profile_threshold(detector: CardTCGuardrailDetector, profile: str) -> float:
    if profile in COMPLIANCE_PROFILES:
        return float(COMPLIANCE_PROFILES[profile].block_threshold)
    if profile in detector.bundle.thresholds:
        return float(detector.bundle.thresholds[profile])
    return float(detector.bundle.thresholds["standard"])


def run_evaluation(
    *,
    eval_path: Path = DEFAULT_EVAL_PATH,
    backend: str = "cpu",
    mode: str = "cascade",
    profile: str = "standard",
    device: str = "cuda:0",
    report_json: Path = DEFAULT_REPORT_JSON,
    summary_md: Path = DEFAULT_SUMMARY_MD,
    max_examples: Optional[int] = None,
    checkpoint_path: Optional[Path] = None,
    log_every: Optional[int] = None,
) -> Dict[str, Any]:
    if not eval_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found at {eval_path}")

    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if max_examples is not None and max_examples > 0:
        rows = rows[:max_examples]

    # Resume from checkpoint if provided and matching config
    cached_by_id: Dict[str, Dict[str, Any]] = {}
    if checkpoint_path is not None and checkpoint_path.is_file():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if (
                rec.get("_backend") == backend
                and rec.get("_mode") == mode
                and rec.get("_profile") == profile
            ):
                cached_by_id[rec["id"]] = rec
        if cached_by_id:
            print(f"Resuming from {checkpoint_path}: {len(cached_by_id)}/{len(rows)} cached", flush=True)

    extractor: BaseSignalExtractor
    if backend == "gpu":
        from card_tc_guardrail.core.extractors import GPUSignalExtractor

        extractor = GPUSignalExtractor(device=device, load_llm=(mode != "fast"))
    else:
        extractor = LightweightCPUExtractor()

    detector = CardTCGuardrailDetector(extractor=extractor)
    profile_thr = _resolve_profile_threshold(detector, profile)

    if log_every is None:
        log_every = 5 if backend == "gpu" else 50

    predictions: List[Dict[str, Any]] = []
    pair_probs: Dict[str, Dict[int, float]] = defaultdict(dict)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    t_loop_start = time.perf_counter()
    new_scored = 0
    escalated_so_far = 0

    for idx, row in enumerate(rows, 1):
        if row["id"] in cached_by_id:
            pred_rec = {k: v for k, v in cached_by_id[row["id"]].items() if not k.startswith("_")}
            pair_probs[row["pair_id"]][int(row["label"])] = float(pred_rec["ranking_score"])
            predictions.append(pred_rec)
            if pred_rec["escalated"]:
                escalated_so_far += 1
            continue

        verdict = detector.check(
            response=row["response"],
            reference=row["reference"],
            question=row.get("question", ""),
            task=row.get("task", "auto"),
            history=row.get("history", ""),
            mode=mode,
            profile=profile,
            issuer=row.get("issuer"),
            include_fallback=False,
        )
        pred_label = 1 if verdict.hallucinated else 0
        ranking_score = float(verdict.probability)
        if verdict.decision.hard_override_triggered and ranking_score < 0.90:
            ranking_score = max(ranking_score, 0.92)

        pred_rec = {
            "id": row["id"],
            "pair_id": row["pair_id"],
            "issuer": row["issuer"],
            "clause_topic": row["clause_topic"],
            "hallucination_type": row["hallucination_type"],
            "task": row["task"],
            "label": int(row["label"]),
            "probability": round(float(verdict.probability), 6),
            "ranking_score": round(ranking_score, 6),
            "pred_label": pred_label,
            "action": verdict.decision.action.value,
            "hard_override": verdict.decision.hard_override_triggered,
            "numeric_mismatches": verdict.numeric_audit.mismatch_count,
            "mode_executed": verdict.mode_executed,
            "escalated": verdict.escalated,
            "latency_ms": round(verdict.seconds * 1000.0, 2),
        }
        pair_probs[row["pair_id"]][int(row["label"])] = ranking_score
        predictions.append(pred_rec)
        new_scored += 1
        if verdict.escalated:
            escalated_so_far += 1

        if checkpoint_path is not None:
            with open(checkpoint_path, "a", encoding="utf-8") as cf:
                cf.write(
                    json.dumps(
                        {**pred_rec, "_backend": backend, "_mode": mode, "_profile": profile},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        if log_every > 0 and (idx % log_every == 0 or idx == len(rows)):
            elapsed = time.perf_counter() - t_loop_start
            avg_s = elapsed / max(1, new_scored)
            remaining = len(rows) - idx
            eta_s = remaining * avg_s
            esc_pct = 100.0 * escalated_so_far / idx
            print(
                f"  [{idx:3d}/{len(rows)}] elapsed={elapsed:6.1f}s | eta={eta_s:6.1f}s | "
                f"avg={avg_s * 1000:6.1f}ms | esc={esc_pct:4.1f}% | "
                f"last={pred_rec['id']} (y={pred_rec['label']}, p={pred_rec['probability']:.3f}, {pred_rec['action']})",
                flush=True,
            )

    y_true = [p["label"] for p in predictions]
    y_prob = [p["ranking_score"] for p in predictions]
    y_raw_prob = [p["probability"] for p in predictions]
    y_pred = [p["pred_label"] for p in predictions]

    overall = compute_metrics(y_true, y_prob, y_pred, with_ci=True)
    prob_only_metrics = compute_metrics(
        y_true, y_raw_prob, [1 if p >= profile_thr else 0 for p in y_raw_prob], with_ci=True
    )

    valid_pairs = [d for d in pair_probs.values() if 0 in d and 1 in d]
    pairwise_wins = sum(1 for d in valid_pairs if d[1] > d[0])
    pairwise_ties = sum(1 for d in valid_pairs if d[1] == d[0])
    pairwise_acc = (pairwise_wins + 0.5 * pairwise_ties) / max(1, len(valid_pairs))

    by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in predictions:
        by_topic[p["clause_topic"]].append(p)
    per_topic = {
        topic: compute_metrics(
            [x["label"] for x in items],
            [x["ranking_score"] for x in items],
            [x["pred_label"] for x in items],
            with_ci=True,
        )
        for topic, items in sorted(by_topic.items())
    }

    by_htype: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in predictions:
        if p["label"] == 1:
            by_htype[p["hallucination_type"]].append(p)
    per_hallucination_type = {
        ht: {
            "n": len(items),
            "detected": sum(x["pred_label"] for x in items),
            "recall": round(sum(x["pred_label"] for x in items) / max(1, len(items)), 4),
            "mean_prob": round(float(np.mean([x["ranking_score"] for x in items])), 4),
        }
        for ht, items in sorted(by_htype.items())
    }

    latencies = [p["latency_ms"] for p in predictions]
    escalation_rate = sum(1 for p in predictions if p["escalated"]) / max(1, len(predictions))

    report: Dict[str, Any] = {
        "dataset": {
            "path": str(eval_path.relative_to(PROJECT_ROOT)),
            "cfpb_quarter": "2026_Q2",
            "total_examples": len(predictions),
            "faithful_examples": sum(1 for y in y_true if y == 0),
            "hallucinated_examples": sum(1 for y in y_true if y == 1),
            "paired_clauses": len(valid_pairs),
            "issuers_count": len({p["issuer"] for p in predictions}),
            "issuers": sorted({p["issuer"] for p in predictions}),
        },
        "config": {
            "backend": backend,
            "extractor_backend": detector.extractor.backend_name,
            "classifier_backend": detector.bundle.backend,
            "model_sha256": detector.bundle.sha256,
            "mode": mode,
            "profile": profile,
            "profile_threshold": profile_thr,
        },
        "overall": {
            **overall,
            "pairwise_ranking_accuracy": round(float(pairwise_acc), 4),
            "escalation_rate": round(float(escalation_rate), 4),
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        },
        "classifier_only_no_override": prob_only_metrics,
        "per_topic": per_topic,
        "per_hallucination_type": per_hallucination_type,
        "predictions": predictions,
    }

    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_md.write_text(_format_markdown_summary(report), encoding="utf-8")
    return report


def _fmt_auc_ci(m: Dict[str, Any]) -> str:
    auc = m.get("roc_auc")
    if auc is None:
        return "n/a"
    lo, hi = m.get("roc_auc_ci95_low"), m.get("roc_auc_ci95_high")
    if lo is not None and hi is not None:
        return f"{auc:.4f} ({lo:.4f}–{hi:.4f})"
    return f"{auc:.4f}"


def _format_markdown_summary(report: Dict[str, Any]) -> str:
    ds = report["dataset"]
    cfg = report["config"]
    ov = report["overall"]
    clf_only = report["classifier_only_no_override"]
    backend_banner = (
        "FULL 4-MODEL CUDA GPU PIPELINE"
        if cfg["backend"] == "gpu"
        else "LIGHTWEIGHT CPU PROXY (DEV/CI ONLY — RUN `--backend gpu` ON T4 FOR PRODUCTION METRICS)"
    )
    lines = [
        "# 2026 Q2 CFPB Credit Card Grounding Evaluation Summary",
        "",
        f"> **Execution Mode:** `{backend_banner}`",
        "",
        f"- **Dataset**: `{ds['path']}` ({ds['total_examples']} examples: {ds['faithful_examples']} faithful, "
        f"{ds['hallucinated_examples']} hallucinated across {ds['paired_clauses']} paired clauses from **{ds['issuers_count']} U.S. issuers**)",
        f"- **Backend / Mode / Profile**: `{cfg['extractor_backend']}` + `{cfg['classifier_backend']}` | "
        f"mode=`{cfg['mode']}` | profile=`{cfg['profile']}` (threshold `{cfg['profile_threshold']:.2f}`)",
        f"- **Model SHA-256**: `{cfg['model_sha256']}`",
        "",
        "## Overall Guardrail Metrics",
        "",
        "| Metric | Full Guardrail (XGBoost + Numeric Policy) | Classifier Only (No Numeric Override) |",
        "|---|---:|---:|",
        f"| ROC-AUC (95% Bootstrap CI) | {_fmt_auc_ci(ov)} | {_fmt_auc_ci(clf_only)} |",
        f"| Pairwise Ranking Accuracy | {ov['pairwise_ranking_accuracy']:.4f} | — |",
        f"| Accuracy | {ov['accuracy']:.4f} | {clf_only['accuracy']:.4f} |",
        f"| Precision | {ov['precision']:.4f} | {clf_only['precision']:.4f} |",
        f"| Recall | {ov['recall']:.4f} | {clf_only['recall']:.4f} |",
        f"| F1 Score | {ov['f1']:.4f} | {clf_only['f1']:.4f} |",
        f"| False Positive Rate (FPR) | {ov['fpr']:.4f} | {clf_only['fpr']:.4f} |",
        f"| Expected Calibration Error (ECE) | {ov['ece']:.4f} | {clf_only['ece']:.4f} |",
        f"| Cascade Escalation Rate | {ov['escalation_rate']:.2%} | — |",
        f"| Mean / P95 Latency | {ov['mean_latency_ms']:.2f} ms / {ov['p95_latency_ms']:.2f} ms | — |",
        "",
        "## Recall by Hallucination Type",
        "",
        "| Hallucination Type | Cases | Detected | Recall | Mean Risk Score |",
        "|---|---:|---:|---:|---:|",
    ]
    for ht, m in report["per_hallucination_type"].items():
        lines.append(f"| `{ht}` | {m['n']} | {m['detected']} | {m['recall']:.4f} | {m['mean_prob']:.4f} |")

    lines.extend(
        [
            "",
            "## Per-Topic Metrics",
            "",
            "| Clause Topic | N | ROC-AUC (95% CI) | Accuracy | Precision | Recall | F1 | FPR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for topic, m in report["per_topic"].items():
        lines.append(
            f"| `{topic}` | {m['n']} | {_fmt_auc_ci(m)} | {m['accuracy']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['fpr']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run CFPB 2026 Q2 credit card grounding evaluation.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--mode", choices=("fast", "cascade", "full"), default="cascade")
    parser.add_argument(
        "--profile",
        choices=("standard", "high_recall", "best_accuracy", "strict_disclosure"),
        default="standard",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--summary-md", type=Path, default=DEFAULT_SUMMARY_MD)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap on number of examples (useful for quick GPU smoke tests).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional JSONL checkpoint file for crash-safe resumable GPU evaluation.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=None,
        help="Print progress + ETA every N examples (defaults to 5 on GPU, 50 on CPU).",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(
        eval_path=args.eval_path,
        backend=args.backend,
        mode=args.mode,
        profile=args.profile,
        device=args.device,
        report_json=args.report_json,
        summary_md=args.summary_md,
        max_examples=args.max_examples,
        checkpoint_path=args.checkpoint,
        log_every=args.log_every,
    )
    ov = report["overall"]
    print(
        f"CFPB Eval ({args.backend}/{args.mode}/{args.profile}, N={ov['n']}): "
        f"ROC-AUC={_fmt_auc_ci(ov)} | Pairwise={ov['pairwise_ranking_accuracy']:.4f} | "
        f"Acc={ov['accuracy']:.4f} | Prec={ov['precision']:.4f} | Rec={ov['recall']:.4f} | "
        f"F1={ov['f1']:.4f} | FPR={ov['fpr']:.4f} | ECE={ov['ece']:.4f} | "
        f"Escalation={ov['escalation_rate']:.1%} | Latency={ov['mean_latency_ms']:.1f}ms",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
