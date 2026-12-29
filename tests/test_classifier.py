"""Tests for SHA-256 verification and exact PurePythonXGBoostModel execution of all 300 real trees."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from card_tc_guardrail.core.classifier import (
    PurePythonXGBoostModel,
    load_verified_classifier,
    sha256_of,
)
from card_tc_guardrail.core.config import DEFAULT_MODEL_CARD_PATH, DEFAULT_MODEL_PATH, FEATURE_ORDER


class TestClassifier(unittest.TestCase):
    def test_sha256_verified_loader_and_300_trees(self) -> None:
        bundle = load_verified_classifier(DEFAULT_MODEL_CARD_PATH, prefer_native_xgboost=False)
        self.assertEqual(bundle.backend, "pure_python_xgboost")
        self.assertEqual(bundle.feature_order, FEATURE_ORDER)
        self.assertEqual(len(bundle.feature_order), 17)
        self.assertEqual(bundle.sha256, sha256_of(DEFAULT_MODEL_PATH))
        self.assertIsInstance(bundle.classifier, PurePythonXGBoostModel)
        self.assertEqual(bundle.classifier.n_trees, 300)
        self.assertAlmostEqual(bundle.classifier.base_score, 0.5, places=6)

    def test_tampered_model_fails_sha256_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            card = json.loads(DEFAULT_MODEL_CARD_PATH.read_text(encoding="utf-8"))
            card["model_sha256"] = "0" * 64
            (td_path / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
            (td_path / card["model_file"]).write_bytes(DEFAULT_MODEL_PATH.read_bytes())
            with self.assertRaises(RuntimeError):
                load_verified_classifier(td_path / "model_card.json")

    def test_monotonic_sanity_and_exact_telescoping_contributions(self) -> None:
        bundle = load_verified_classifier(DEFAULT_MODEL_CARD_PATH, prefer_native_xgboost=False)

        faithful_vec = {
            "nli_entail_min": 0.94,
            "nli_entail_mean": 0.96,
            "nli_neutral_max": 0.04,
            "nli_contra_max": 0.005,
            "frac_not_entailed": 0.0,
            "judge_claim_max": 0.03,
            "judge_claim_mean": 0.02,
            "judge_whole_answer": 0.03,
            "summac_min_support": 0.90,
            "summac_mean_support": 0.93,
            "summac_max_contra": 0.01,
            "hyb_unsupported_factual": 0.04,
            "hyb_entity_unsupported": 0.04,
            "hyb_max_neutral_factual": 0.03,
            "lettuce_max_prob": 0.05,
            "lettuce_frac_flagged": 0.0,
            "has_history": 0.0,
        }
        halluc_vec = {
            "nli_entail_min": 0.02,
            "nli_entail_mean": 0.08,
            "nli_neutral_max": 0.25,
            "nli_contra_max": 0.95,
            "frac_not_entailed": 1.0,
            "judge_claim_max": 0.98,
            "judge_claim_mean": 0.95,
            "judge_whole_answer": 0.97,
            "summac_min_support": -0.88,
            "summac_mean_support": -0.75,
            "summac_max_contra": 0.95,
            "hyb_unsupported_factual": 0.95,
            "hyb_entity_unsupported": 0.96,
            "hyb_max_neutral_factual": 0.45,
            "lettuce_max_prob": 0.96,
            "lettuce_frac_flagged": 0.78,
            "has_history": 0.0,
        }

        p_faith = bundle.predict_probability(faithful_vec)
        p_halluc = bundle.predict_probability(halluc_vec)

        self.assertGreaterEqual(p_faith, 0.0)
        self.assertLessEqual(p_faith, 1.0)
        self.assertGreaterEqual(p_halluc, 0.0)
        self.assertLessEqual(p_halluc, 1.0)
        self.assertLess(p_faith, 0.35)
        self.assertGreater(p_halluc, 0.70)
        self.assertGreater(p_halluc, p_faith + 0.40)

        # Verify NaN routing works without crashing
        partial_vec = {k: (v if k in ("summac_min_support", "lettuce_max_prob", "has_history") else float("nan")) for k, v in faithful_vec.items()}
        p_partial = bundle.predict_probability(partial_vec)
        self.assertTrue(0.0 <= p_partial <= 1.0)

        # Verify path-delta contributions telescope exactly to margin
        X = bundle.to_dataframe(halluc_vec)
        margin = float(bundle.classifier.predict_margin(X)[0])
        raw_contribs = bundle.classifier.predict_contribs(X)[0]
        self.assertEqual(len(raw_contribs), 18)
        self.assertAlmostEqual(float(raw_contribs.sum()), margin, places=5)

        ranked = bundle.feature_contributions(halluc_vec)
        self.assertEqual(len(ranked), 17)
        abs_effects = [abs(eff) for _, eff, _ in ranked]
        self.assertEqual(abs_effects, sorted(abs_effects, reverse=True))
        self.assertFalse(any(math.isnan(eff) for _, eff, _ in ranked))


if __name__ == "__main__":
    unittest.main()
