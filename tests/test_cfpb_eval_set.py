"""Validation tests for the real 2026 Q2 CFPB Credit Card Grounding Eval Set and Q22026 provenance."""

from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

from card_tc_guardrail.core.config import PROJECT_ROOT

EVAL_JSONL = PROJECT_ROOT / "eval" / "cfpb_grounding_eval.jsonl"
RAW_PDFS_DIR = PROJECT_ROOT / "data" / "cfpb_agreements" / "raw_pdfs"
MANIFEST_JSON = RAW_PDFS_DIR / "manifest.json"
EXTRACTED_TEXT_DIR = PROJECT_ROOT / "data" / "cfpb_agreements" / "extracted_text"

REQUIRED_FIELDS = {
    "id",
    "pair_id",
    "cfpb_quarter",
    "issuer",
    "source_pdf",
    "source_txt",
    "archive_path",
    "pdf_sha256",
    "clause_topic",
    "hallucination_type",
    "task",
    "question",
    "history",
    "reference",
    "response",
    "label",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestCFPBEvalSet(unittest.TestCase):
    def test_eval_set_balance_schema_and_provenance(self) -> None:
        self.assertTrue(EVAL_JSONL.is_file(), f"Missing {EVAL_JSONL}")
        self.assertTrue(MANIFEST_JSON.is_file(), f"Missing {MANIFEST_JSON}")

        manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
        manifest_by_pdf = {m["local_file"]: m for m in manifest}
        rows = [json.loads(line) for line in EVAL_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]

        # Size and exact 50/50 label balance (232 paired examples across 24 U.S. issuers)
        self.assertGreaterEqual(len(rows), 200)
        labels = Counter(r["label"] for r in rows)
        self.assertEqual(labels[0], labels[1])
        self.assertGreaterEqual(labels[0], 100)

        # At least 20 distinct real U.S. English issuers and >=20 examples per clause topic
        issuers = {r["issuer"] for r in rows}
        self.assertGreaterEqual(len(issuers), 20)
        topic_counts = Counter(r["clause_topic"] for r in rows)
        for topic, cnt in topic_counts.items():
            self.assertGreaterEqual(cnt, 20, f"Topic {topic} has too few examples ({cnt})")

        # Every pair_id has exactly one faithful (0) and one hallucinated (1) sharing identical reference
        pairs: dict[str, list[dict]] = {}
        disk_sha_cache: dict[str, str] = {}

        for row in rows:
            missing = REQUIRED_FIELDS - set(row.keys())
            self.assertEqual(missing, set(), f"Missing fields in {row.get('id')}: {missing}")
            self.assertEqual(row["cfpb_quarter"], "2026_Q2")
            self.assertTrue(row["source_pdf"].startswith("Q22026/"))
            self.assertNotIn("Tarjeta", row["source_pdf"])
            self.assertIn(row["source_pdf"], manifest_by_pdf)

            m = manifest_by_pdf[row["source_pdf"]]
            self.assertEqual(row["pdf_sha256"], m["sha256"])
            self.assertEqual(row["issuer"], m["issuer"])

            # Verify on-disk Q22026 PDF SHA-256 directly whenever local Q22026 archive is present
            pdf_on_disk = RAW_PDFS_DIR / row["source_pdf"]
            if pdf_on_disk.is_file():
                if row["source_pdf"] not in disk_sha_cache:
                    disk_sha_cache[row["source_pdf"]] = _sha256(pdf_on_disk)
                self.assertEqual(row["pdf_sha256"], disk_sha_cache[row["source_pdf"]])

            # Verify exact verbatim containment inside extracted text and 150-900 word length
            txt_path = EXTRACTED_TEXT_DIR / row["source_txt"]
            self.assertTrue(txt_path.is_file(), f"Missing extracted text {txt_path}")
            raw_txt = txt_path.read_text(encoding="utf-8")
            self.assertIn(row["reference"], raw_txt, f"Reference not verbatim in {row['source_txt']} for {row['id']}")
            wc = len(row["reference"].split())
            self.assertGreaterEqual(wc, 150, f"Reference too short ({wc} words) for {row['id']}")
            self.assertLessEqual(wc, 900, f"Reference too long ({wc} words) for {row['id']}")

            pairs.setdefault(row["pair_id"], []).append(row)

        for pid, items in pairs.items():
            self.assertEqual(len(items), 2, f"Pair {pid} does not have 2 entries")
            self.assertEqual({i["label"] for i in items}, {0, 1})
            self.assertEqual(items[0]["reference"], items[1]["reference"])

        # Verify multi-turn dialogue rows exist with history populated
        dialogue_rows = [r for r in rows if r["history"].strip()]
        self.assertGreaterEqual(len(dialogue_rows), 10)


if __name__ == "__main__":
    unittest.main()
