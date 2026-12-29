"""Tests for financial numeric/fee/day contradiction auditing, guardrail policy routing, and audit store."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from card_tc_guardrail.core.detector import CardTCGuardrailDetector
from card_tc_guardrail.domain.audit_store import ComplianceAuditStore
from card_tc_guardrail.domain.guardrail_policy import GuardrailAction, evaluate_guardrail_policy
from card_tc_guardrail.domain.numeric_audit import audit_financial_numbers


class TestNumericAndPolicy(unittest.TestCase):
    def test_numeric_audit_matches_accurate_disclosures(self) -> None:
        ref = (
            "Purchase Annual Percentage Rate (APR): 16.74%. Cash Advance APR: 28.49%. "
            "Annual Membership Fee: $550 to $795. Foreign Transactions: None. "
            "Your due date will be a minimum of 21 days after the close of each billing cycle."
        )
        resp = (
            "The Purchase APR is 16.74%, Cash Advance APR is 28.49%, Annual Membership Fee is $550 to $795, "
            "there is no foreign transaction fee, and your due date is at least 21 days after closing."
        )
        res = audit_financial_numbers(resp, ref)
        self.assertFalse(res.has_mismatch)
        self.assertFalse(res.has_unsupported_number)
        self.assertGreaterEqual(res.match_count, 4)

    def test_numeric_audit_catches_apr_fee_and_day_mismatches(self) -> None:
        ref = (
            "Annual Percentage Rate (APR) for Purchases: 28.99%. Annual Fee: $95. "
            "Late Payment: Up to $40. Your due date is at least 25 days after the close of each billing cycle."
        )
        resp = (
            "The Purchase APR is 14.99%, the Annual Fee is $0, the Late Payment fee is up to $15, "
            "and your due date is at least 35 days after closing."
        )
        res = audit_financial_numbers(resp, ref)
        self.assertTrue(res.has_mismatch)
        self.assertGreaterEqual(res.mismatch_count, 3)

    def test_numeric_audit_catches_false_no_fee_claim(self) -> None:
        ref = "Foreign Transaction: 3% of the amount in U.S. dollars of each foreign transaction. Penalty APR: 33.99% (V)."
        resp = "There is no foreign transaction fee and the card has no Penalty APR."
        res = audit_financial_numbers(resp, ref)
        self.assertTrue(res.has_mismatch)
        statuses = {f.status for f in res.findings}
        self.assertIn("POLICY_NEGATION_MISMATCH", statuses)

    def test_guardrail_policy_routing_and_hard_override(self) -> None:
        # Clean allow
        d_allow = evaluate_guardrail_policy(probability=0.12, profile_name="standard")
        self.assertEqual(d_allow.action, GuardrailAction.ALLOW)
        self.assertIsNone(d_allow.safe_fallback_response)

        # Borderline warn
        d_warn = evaluate_guardrail_policy(probability=0.43, profile_name="standard")
        self.assertEqual(d_warn.action, GuardrailAction.WARN_VERIFY)
        self.assertIsNone(d_warn.safe_fallback_response)

        # High probability block + safe fallback
        d_block = evaluate_guardrail_policy(
            probability=0.78, profile_name="standard", issuer="PNC Bank N.A.", product="Standard Card"
        )
        self.assertEqual(d_block.action, GuardrailAction.BLOCK_AND_FALLBACK)
        self.assertIsNotNone(d_block.safe_fallback_response)
        self.assertIn("PNC Bank N.A.", d_block.safe_fallback_response or "")

        # Hard numeric mismatch override even when probability is low
        ref = "Annual Percentage Rate (APR) for Purchases: 29.99%."
        resp = "The Purchase APR is 11.99%."
        na = audit_financial_numbers(resp, ref)
        d_override = evaluate_guardrail_policy(
            probability=0.15, profile_name="standard", numeric_audit=na, issuer="Synchrony"
        )
        self.assertEqual(d_override.action, GuardrailAction.BLOCK_AND_FALLBACK)
        self.assertTrue(d_override.hard_override_triggered)

    def test_audit_store_sqlite_and_jsonl_persistence(self) -> None:
        det = CardTCGuardrailDetector()
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "audit.db"
            jsonl_path = Path(td) / "audit.jsonl"
            store = ComplianceAuditStore(db_path=db_path, jsonl_path=jsonl_path)

            ref = "Annual Fee: $395. Purchase APR: 19.49% to 27.49%."
            v1 = det.check("The Annual Fee is $395.", ref, question="Annual fee?", mode="cascade")
            v2 = det.check("The Annual Fee is $0 and waived for life.", ref, question="Annual fee?", mode="cascade")

            r1 = store.record(
                question="Annual fee?", history="", reference=ref, response="The Annual Fee is $395.",
                verdict=v1, issuer="Bank of America", product="Atmos Summit",
            )
            r2 = store.record(
                question="Annual fee?", history="", reference=ref, response="The Annual Fee is $0 and waived for life.",
                verdict=v2, issuer="Bank of America", product="Atmos Summit",
            )

            self.assertEqual(store.count(), 2)
            self.assertEqual(store.count(action="BLOCK_AND_FALLBACK"), 1)
            self.assertIsNotNone(store.get(r1.audit_id))
            self.assertEqual(store.get(r2.audit_id).action, "BLOCK_AND_FALLBACK")

            # Verify JSONL mirror has both records and SHA-256 digests
            lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(len(lines[0]["input_sha256"]), 64)
            self.assertEqual(len(lines[0]["reference_sha256"]), 64)
            self.assertEqual(len(lines[0]["output_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
