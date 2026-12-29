#!/usr/bin/env python3
"""Optional HTTP Range-streaming CLI helper to reproduce selected CFPB Q2 2026 PDFs if absent.

Primary data source for this project is the local CFPB Q2 2026 archive at
`data/cfpb_agreements/raw_pdfs/Q22026/` (indexed via `scripts/index_q22026_corpus.py`).

If `raw_pdfs/Q22026/` is not present locally (e.g., on a fresh CI runner or cloud box),
this script reads only the ZIP End-of-Central-Directory (EOCD) and Central Directory from
    https://files.consumerfinance.gov/a/assets/bulk_agreements/{quarter}.zip
via HTTP Range requests and downloads selected issuer PDFs directly into the exact
`Q22026/<ISSUER>/<PDF>` layout without downloading the full ~2.3 GB archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.request import Request, urlopen

CFPB_URL_TEMPLATE = "https://files.consumerfinance.gov/a/assets/bulk_agreements/{quarter}.zip"
DEFAULT_ISSUERS = [
    "JPMORGAN CHASE",
    "BANK OF AMERICA",
    "CAPITAL ONE",
    "CITIBANK",
    "UNION BANK & TRUST",
    "U.S. BANK",
    "BARCLAYS BANK DELAWARE",
    "NAVY FEDERAL CREDIT UNION",
    "SYNCHRONY FINANCIAL",
    "PNC BANK",
]


def _http_range(url: str, start: int, end: int, timeout: int = 30) -> bytes:
    req = Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "card-tc-guardrail/0.1"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_content_length(url: str, timeout: int = 30) -> int:
    req = Request(url, method="HEAD", headers={"User-Agent": "card-tc-guardrail/0.1"})
    with urlopen(req, timeout=timeout) as resp:
        length = resp.headers.get("Content-Length")
        if not length:
            raise RuntimeError(f"Server did not return Content-Length for {url}")
        return int(length)


def list_remote_zip_entries(url: str) -> List[Dict[str, Any]]:
    """Read ZIP64/ZIP Central Directory via HTTP Range requests without downloading member data."""
    total_size = _http_content_length(url)
    tail_size = min(65536 + 22, total_size)
    tail = _http_range(url, total_size - tail_size, total_size - 1)

    eocd_sig = b"PK\x05\x06"
    eocd_pos = tail.rfind(eocd_sig)
    if eocd_pos < 0:
        raise RuntimeError("Could not locate ZIP End-of-Central-Directory record.")

    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
    if cd_size == 0xFFFFFFFF or cd_offset == 0xFFFFFFFF:
        # ZIP64 EOCD locator sits 20 bytes before EOCD
        loc_pos = eocd_pos - 20
        if loc_pos < 0 or tail[loc_pos : loc_pos + 4] != b"PK\x06\x07":
            raise RuntimeError("ZIP64 archive detected but ZIP64 EOCD locator was not found.")
        zip64_eocd_offset = struct.unpack_from("<Q", tail, loc_pos + 8)[0]
        z64 = _http_range(url, zip64_eocd_offset, zip64_eocd_offset + 55)
        if z64[:4] != b"PK\x06\x06":
            raise RuntimeError("Invalid ZIP64 EOCD signature.")
        cd_size, cd_offset = struct.unpack_from("<QQ", z64, 40)

    cd_bytes = _http_range(url, cd_offset, cd_offset + cd_size - 1)
    entries: List[Dict[str, Any]] = []
    pos = 0
    while pos < len(cd_bytes):
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            comp_method,
            comp_size,
            uncomp_size,
            name_len,
            extra_len,
            comment_len,
            local_offset,
        ) = struct.unpack_from("<HxxxxxxIIHHHxxxxxxxxI", cd_bytes, pos + 10)
        name_start = pos + 46
        name_end = name_start + name_len
        filename = cd_bytes[name_start:name_end].decode("utf-8", errors="replace")

        extra = cd_bytes[name_end : name_end + extra_len]
        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or local_offset == 0xFFFFFFFF:
            epos = 0
            while epos + 4 <= len(extra):
                hid, hlen = struct.unpack_from("<HH", extra, epos)
                epos += 4
                if hid == 0x0001:
                    fpos = epos
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack_from("<Q", extra, fpos)[0]
                        fpos += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack_from("<Q", extra, fpos)[0]
                        fpos += 8
                    if local_offset == 0xFFFFFFFF:
                        local_offset = struct.unpack_from("<Q", extra, fpos)[0]
                    break
                epos += hlen

        entries.append(
            {
                "filename": filename,
                "comp_method": comp_method,
                "comp_size": comp_size,
                "uncomp_size": uncomp_size,
                "local_offset": local_offset,
            }
        )
        pos = name_end + extra_len + comment_len
    return entries


def download_zip_member(url: str, entry: Dict[str, Any]) -> bytes:
    """Download and decompress a single ZIP member via one HTTP Range request."""
    offset = int(entry["local_offset"])
    header = _http_range(url, offset, offset + 29)
    if header[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid local file header for {entry['filename']}")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    data_start = offset + 30 + name_len + extra_len
    raw = _http_range(url, data_start, data_start + int(entry["comp_size"]) - 1)
    if entry["comp_method"] == 0:
        return raw
    if entry["comp_method"] == 8:
        return zlib.decompress(raw, -zlib.MAX_WBITS)
    raise RuntimeError(f"Unsupported ZIP compression method {entry['comp_method']}")


def fetch_selected_agreements(
    *,
    quarter: str,
    issuers: Sequence[str],
    per_issuer: int,
    output_dir: Path,
    skip_spanish: bool = True,
) -> List[Dict[str, Any]]:
    url = CFPB_URL_TEMPLATE.format(quarter=quarter)
    entries = list_remote_zip_entries(url)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, Any]] = []
    idx = 0
    for issuer_query in issuers:
        matched = [
            e
            for e in entries
            if e["filename"].lower().endswith(".pdf")
            and issuer_query.lower() in e["filename"].lower()
            and (not skip_spanish or "tarjeta" not in e["filename"].lower())
            and 25_000 <= e["uncomp_size"] <= 800_000
        ][:per_issuer]

        for entry in matched:
            idx += 1
            data = download_zip_member(url, entry)
            rel_archive_path = entry["filename"].lstrip("/")
            parts = rel_archive_path.split("/")
            issuer_name = parts[1] if len(parts) >= 3 else issuer_query
            out_file = output_dir / rel_archive_path
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_bytes(data)
            manifest.append(
                {
                    "id": f"cfpb_{quarter.lower().replace('_', '')}_{idx:02d}",
                    "quarter": quarter,
                    "source_url": url,
                    "archive_path": rel_archive_path,
                    "issuer": issuer_name,
                    "local_file": rel_archive_path,
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Range-stream selected CFPB credit card agreement PDFs.")
    parser.add_argument("--quarter", default="2026_Q2", help="CFPB quarter archive name (e.g., 2026_Q2)")
    parser.add_argument("--per-issuer", type=int, default=2, help="Max PDFs to download per issuer")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "cfpb_agreements" / "raw_pdfs",
    )
    parser.add_argument("--issuers", nargs="*", default=DEFAULT_ISSUERS)
    args = parser.parse_args()

    manifest = fetch_selected_agreements(
        quarter=args.quarter,
        issuers=args.issuers,
        per_issuer=args.per_issuer,
        output_dir=args.output_dir,
    )
    print(f"Downloaded {len(manifest)} agreements into {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
