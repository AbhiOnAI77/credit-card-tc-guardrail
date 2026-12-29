# CFPB Q2 2026 Raw Agreements Directory

The full Consumer Financial Protection Bureau (CFPB) Q2 2026 Credit Card Agreements bulk archive (`Q22026/`, **5,320 PDFs across 806 U.S. issuers**, ~2.43 GB) is excluded from Git to keep the repository lightweight.

- **`manifest.json`** pins the SHA-256 hashes and archive paths of the English Q2 2026 agreements referenced by `eval/cfpb_grounding_eval.jsonl`.
- **`q22026_corpus_index.json`** records the full 5,320-PDF corpus summary indexed from the official `2026_Q2.zip` CFPB release.
- **`../extracted_text/`** contains the 37 extracted English agreement texts required to run full verbatim-containment tests (`tests/test_cfpb_eval_set.py`) offline and in CI.

## Reproducing Raw PDFs Locally

Option 1 — Download the official CFPB quarterly bulk archive from [consumerfinance.gov/credit-cards/agreements](https://www.consumerfinance.gov/credit-cards/agreements/) and unzip it into `data/cfpb_agreements/raw_pdfs/Q22026/`, then run:

```bash
python scripts/index_q22026_corpus.py
```

Option 2 — Stream-download selected issuer PDFs via HTTP Range requests without downloading the full 2.3 GB ZIP:

```bash
python scripts/fetch_cfpb_agreements.py --quarter 2026_Q2 --out-dir data/cfpb_agreements/raw_pdfs
```
