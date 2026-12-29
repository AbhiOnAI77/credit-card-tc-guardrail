"""FastAPI TestClient integration tests for health, model-card, guardrail check, batch audit, and logs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from card_tc_guardrail.api.app import create_app
from card_tc_guardrail.core.detector import CardTCGuardrailDetector
from card_tc_guardrail.domain.audit_store import ComplianceAuditStore


class TestGuardrailAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "test_audit.db"
        store = ComplianceAuditStore(db_path=db_path)
        detector = CardTCGuardrailDetector()
        self.app = create_app(detector=detector, audit_store=store)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_health_and_model_card(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        body = r_health.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(len(body["model_sha256"]), 64)

        r_card = self.client.get("/v1/model-card")
        self.assertEqual(r_card.status_code, 200)
        card = r_card.json()
        self.assertEqual(card["classifier"], "XGBoost")
        self.assertEqual(len(card["features"]), 17)
        self.assertTrue(card["runtime"]["sha256_verified"])

    def test_guardrail_check_allow_and_block(self) -> None:
        ref = (
            "Purchase Annual Percentage Rate (APR): 16.74%. Cash Advance APR: 28.49%. "
            "Annual Membership Fee: $550 to $795. Foreign Transactions: None."
        )

        # Faithful response -> ALLOW
        r_ok = self.client.post(
            "/v1/guardrail/check",
            json={
                "issuer": "JPMorgan Chase Bank, N.A.",
                "product": "COL00058",
                "question": "What is the Purchase APR and Foreign Transaction fee?",
                "reference": ref,
                "response": "The Purchase APR is 16.74% and there is no foreign transaction fee.",
                "mode": "cascade",
                "profile": "standard",
            },
        )
        self.assertEqual(r_ok.status_code, 200)
        ok_data = r_ok.json()
        self.assertEqual(ok_data["action"], "ALLOW")
        self.assertFalse(ok_data["hallucinated"])
        self.assertIsNotNone(ok_data["audit_id"])
        self.assertEqual(ok_data["numeric_audit"]["mismatch_count"], 0)

        # Contradicted response -> BLOCK_AND_FALLBACK
        r_bad = self.client.post(
            "/v1/guardrail/check",
            json={
                "issuer": "JPMorgan Chase Bank, N.A.",
                "product": "COL00058",
                "question": "What is the Purchase APR and Annual Fee?",
                "reference": ref,
                "response": "The Purchase APR is 9.99% and the Annual Membership Fee is $0.",
                "mode": "cascade",
                "profile": "strict_disclosure",
            },
        )
        self.assertEqual(r_bad.status_code, 200)
        bad_data = r_bad.json()
        self.assertEqual(bad_data["action"], "BLOCK_AND_FALLBACK")
        self.assertTrue(bad_data["hallucinated"])
        self.assertTrue(bad_data["decision"]["hard_override_triggered"])
        self.assertIsNotNone(bad_data["decision"]["safe_fallback_response"])

    def test_batch_audit_and_paginated_logs(self) -> None:
        ref = (
            "Annual Fee: $0. Foreign Transaction: 3% of the amount in U.S. dollars of each foreign transaction. "
            "Late Payment: Up to $38."
        )
        r_batch = self.client.post(
            "/v1/audit/batch",
            json={
                "mode": "cascade",
                "profile": "standard",
                "items": [
                    {
                        "item_id": "row_1",
                        "issuer": "PNC Bank N.A.",
                        "question": "What is the foreign transaction fee?",
                        "reference": ref,
                        "response": "PNC charges a 3% foreign transaction fee and has a $0 annual fee.",
                    },
                    {
                        "item_id": "row_2",
                        "issuer": "PNC Bank N.A.",
                        "question": "What is the foreign transaction fee?",
                        "reference": ref,
                        "response": "PNC charges no foreign transaction fee and a $95 annual fee.",
                    },
                ],
            },
        )
        self.assertEqual(r_batch.status_code, 200)
        b = r_batch.json()
        self.assertEqual(b["total"], 2)
        self.assertEqual(b["allow_count"], 1)
        self.assertEqual(b["block_count"], 1)

        r_logs = self.client.get("/v1/audit/logs", params={"limit": 10, "offset": 0, "issuer": "PNC Bank N.A."})
        self.assertEqual(r_logs.status_code, 200)
        logs = r_logs.json()
        self.assertEqual(logs["total"], 2)
        self.assertEqual(len(logs["items"]), 2)

        r_blocked = self.client.get("/v1/audit/logs", params={"action": "BLOCK_AND_FALLBACK"})
        self.assertEqual(r_blocked.status_code, 200)
        self.assertEqual(r_blocked.json()["total"], 1)


if __name__ == "__main__":
    unittest.main()
