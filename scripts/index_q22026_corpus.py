#!/usr/bin/env python3
"""Index the local CFPB Q2 2026 raw PDF corpus (`data/cfpb_agreements/raw_pdfs/Q22026/`).

Scans all issuer subdirectories under `raw_pdfs/Q22026/`, computes live corpus statistics
(issuer count, PDF count, total bytes), verifies SHA-256 digests directly on disk for every
English agreement paired with `data/cfpb_agreements/extracted_text/*.txt`, and writes a
verified `data/cfpb_agreements/raw_pdfs/manifest.json` where `local_file` points directly
to the real PDF inside `Q22026/...`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PDFS_DIR = PROJECT_ROOT / "data" / "cfpb_agreements" / "raw_pdfs"
Q22026_DIR = RAW_PDFS_DIR / "Q22026"
EXTRACTED_TEXT_DIR = PROJECT_ROOT / "data" / "cfpb_agreements" / "extracted_text"
MANIFEST_PATH = RAW_PDFS_DIR / "manifest.json"
CORPUS_SUMMARY_PATH = RAW_PDFS_DIR / "q22026_corpus_index.json"

CFPB_Q2_2026_SOURCE_URL = "https://files.consumerfinance.gov/a/assets/bulk_agreements/2026_Q2.zip"

# Curated 1-to-1 English agreements mapped directly to raw_pdfs/Q22026/<ISSUER>/<PDF>
ENGLISH_Q22026_MAPPINGS: List[Tuple[str, str, str]] = [
    (
        "cfpb_2026q2_01",
        "01_COL00058-271321.txt",
        "Q22026/JPMORGAN CHASE BANK, NATIONAL ASSOCIATION/COL00058-271321.pdf",
    ),
    (
        "cfpb_2026q2_02",
        "02_COL00093-271339.txt",
        "Q22026/JPMORGAN CHASE BANK, NATIONAL ASSOCIATION/COL00093-271339.pdf",
    ),
    (
        "cfpb_2026q2_03",
        "03_Atmos_Rewards_Summit_Visa_Infinite_English-615673.txt",
        "Q22026/BANK OF AMERICA, NATIONAL ASSOCIATION/Atmos Rewards Summit Visa Infinite English-615673.pdf",
    ),
    (
        "cfpb_2026q2_04",
        "04_Atmos_Rewards_Ascent_Visa_Signature_English-615672.txt",
        "Q22026/BANK OF AMERICA, NATIONAL ASSOCIATION/Atmos Rewards Ascent Visa Signature English-615672.pdf",
    ),
    (
        "cfpb_2026q2_05",
        "05_Credit-Card-Agreement-for-NeimanMarcus-Bergdorf-Goodman-Cards-in-Capital-One-N.A.-255660.txt",
        "Q22026/CAPITAL ONE, NATIONAL ASSOCIATION/Credit-Card-Agreement-for-NeimanMarcus-Bergdorf-Goodman-Cards-in-Capital-One-N.A.-255660.pdf",
    ),
    (
        "cfpb_2026q2_06",
        "06_Credit-Card-Agreement-for-Menards-BIG-Cards-in-Capital-One-N.A.-255661.txt",
        "Q22026/CAPITAL ONE, NATIONAL ASSOCIATION/Credit-Card-Agreement-for-Menards-BIG-Cards-in-Capital-One-N.A.-255661.pdf",
    ),
    (
        "cfpb_2026q2_07",
        "07_BBY_Visa_Addendum_76_0326_vf-256116.txt",
        "Q22026/CITIBANK, N.A./BBY Visa Addendum 76 0326 vf-256116.pdf",
    ),
    (
        "cfpb_2026q2_08",
        "08_TSC_Visa_Card_Addendum_103_0326_vf2-336811.txt",
        "Q22026/CITIBANK, N.A./TSC Visa Card Addendum 103 0326 vf2-336811.pdf",
    ),
    (
        "cfpb_2026q2_11",
        "11_Travel_Rewards_American_Express_Card_Terms_and_Conditions-258017.txt",
        "Q22026/UNION BANK & TRUST/Travel Rewards American Express Card Terms and Conditions-258017.pdf",
    ),
    (
        "cfpb_2026q2_12",
        "12_Cash_Rewards_American_Express_Card_Terms_and_Conditions-258018.txt",
        "Q22026/UNION BANK & TRUST/Cash Rewards American Express Card Terms and Conditions-258018.pdf",
    ),
    (
        "cfpb_2026q2_13",
        "13_FR006213482_z16_ELAN_FID_2Q2026-255580.txt",
        "Q22026/U.S. BANK NATIONAL ASSOCIATION/FR006213482_z16_ELAN_FID_2Q2026-255580.pdf",
    ),
    (
        "cfpb_2026q2_14",
        "14_FR006213482_06_USBLOC_2Q2026-255574.txt",
        "Q22026/U.S. BANK NATIONAL ASSOCIATION/FR006213482_06_USBLOC_2Q2026-255574.pdf",
    ),
    (
        "cfpb_2026q2_15",
        "15_GapPrivateLabelAddendum_073026-306168.txt",
        "Q22026/BARCLAYS BANK DELAWARE/GapPrivateLabelAddendum_073026-306168.pdf",
    ),
    (
        "cfpb_2026q2_16",
        "16_GapPrivateLabelPricing_073026-306168.txt",
        "Q22026/BARCLAYS BANK DELAWARE/GapPrivateLabelPricing_073026-306168.pdf",
    ),
    (
        "cfpb_2026q2_17",
        "17_573CC__2-26_-617071.txt",
        "Q22026/NAVY FEDERAL CREDIT UNION/573CC (2-26)-617071.pdf",
    ),
    (
        "cfpb_2026q2_18",
        "18_Phillips_66_CC-Conoco_CC-76_CC-P66_Aviation_Credit_Card_Agreement_and_Pricing_Addendum-267528.txt",
        "Q22026/SYNCHRONY FINANCIAL/Phillips_66_CC-Conoco_CC-76_CC-P66_Aviation_Credit Card Agreement and Pricing Addendum-267528.pdf",
    ),
    (
        "cfpb_2026q2_19",
        "19_The_Number_Credit_Card_Account_Agreement_and_Pricing_Information-267567.txt",
        "Q22026/SYNCHRONY FINANCIAL/The Number Credit Card Account Agreement and Pricing Information-267567.pdf",
    ),
    (
        "cfpb_2026q2_20",
        "20_42061_pnc_agreement_STANDARD_cc_k10554__2__R-377692_1_06882000000UHyyAAG.txt",
        "Q22026/PNC Bank N.A./42061_pnc_agreement_STANDARD_cc_k10554 (2)_R-377692_1_06882000000UHyyAAG.pdf",
    ),
    (
        "cfpb_2026q2_21",
        "21_42061_pnc_agreement_STANDARD_cc_k10554__2__R-377692.txt",
        "Q22026/PNC Bank N.A./42061_pnc_agreement_STANDARD_cc_k10554 (2)_R-377692.pdf",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index_q22026_corpus(
    raw_pdfs_dir: Path = RAW_PDFS_DIR,
    extracted_text_dir: Path = EXTRACTED_TEXT_DIR,
    manifest_path: Path = MANIFEST_PATH,
    write_corpus_summary: bool = True,
) -> Dict[str, Any]:
    q2_dir = raw_pdfs_dir / "Q22026"
    if not q2_dir.is_dir():
        raise FileNotFoundError(
            f"CFPB Q2 2026 PDF directory not found at {q2_dir}. "
            "Place the extracted CFPB 2026_Q2 archive at data/cfpb_agreements/raw_pdfs/Q22026/."
        )

    issuer_dirs = sorted(d for d in q2_dir.iterdir() if d.is_dir())
    all_pdfs = list(q2_dir.rglob("*.pdf"))
    total_bytes = sum(p.stat().st_size for p in all_pdfs)

    manifest: List[Dict[str, Any]] = []
    for rec_id, txt_name, rel_pdf_path in ENGLISH_Q22026_MAPPINGS:
        pdf_path = raw_pdfs_dir / rel_pdf_path
        txt_path = extracted_text_dir / txt_name
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Expected Q22026 PDF not found on disk: {pdf_path}")
        if not txt_path.is_file():
            raise FileNotFoundError(f"Expected extracted text not found on disk: {txt_path}")

        parts = Path(rel_pdf_path).parts
        issuer = parts[1] if len(parts) >= 3 else "UNKNOWN"
        manifest.append(
            {
                "id": rec_id,
                "quarter": "2026_Q2",
                "source_url": CFPB_Q2_2026_SOURCE_URL,
                "archive_path": rel_pdf_path,
                "issuer": issuer,
                "local_file": rel_pdf_path,
                "extracted_text": txt_name,
                "size_bytes": pdf_path.stat().st_size,
                "sha256": sha256_file(pdf_path),
            }
        )

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "quarter": "2026_Q2",
        "corpus_root": "data/cfpb_agreements/raw_pdfs/Q22026",
        "total_issuers": len(issuer_dirs),
        "total_pdfs": len(all_pdfs),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "verified_english_agreements": len(manifest),
        "verified_issuers": sorted({m["issuer"] for m in manifest}),
    }
    if write_corpus_summary:
        (raw_pdfs_dir / "q22026_corpus_index.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Index local CFPB Q2 2026 PDFs and rebuild manifest.json.")
    parser.add_argument("--raw-pdfs-dir", type=Path, default=RAW_PDFS_DIR)
    parser.add_argument("--extracted-text-dir", type=Path, default=EXTRACTED_TEXT_DIR)
    args = parser.parse_args()

    summary = index_q22026_corpus(
        raw_pdfs_dir=args.raw_pdfs_dir,
        extracted_text_dir=args.extracted_text_dir,
        manifest_path=args.raw_pdfs_dir / "manifest.json",
    )
    print(
        f"Indexed CFPB Q2 2026 corpus: {summary['total_pdfs']:,} PDFs across {summary['total_issuers']:,} issuers "
        f"({summary['total_size_mb']:.1f} MB). Verified {summary['verified_english_agreements']} English agreements "
        f"across {len(summary['verified_issuers'])} major issuers in manifest.json."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
