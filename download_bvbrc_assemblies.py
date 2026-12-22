#!/usr/bin/env python3
"""Download BV-BRC genome assemblies (FASTA) for the phenotyped assembly-only isolates.

The BV-BRC FTP host (ftp.bvbrc.org) is not reachable from all networks, so this
pulls contigs through the public BV-BRC data API instead:

  /api/genome_sequence/?eq(genome_id,<id>)&http_accept=application/dna+fasta

Each genome is written to <out>/<genome_id>.fna and validated (must be FASTA and
within a plausible size range for E. coli). A manifest records status, byte size,
contig count, and total assembly length so failures are explicit rather than silent.

Usage:
  python download_bvbrc_assemblies.py                  # all genomes in the list
  python download_bvbrc_assemblies.py --limit 3        # smoke test
  python download_bvbrc_assemblies.py --force          # re-download existing
"""

from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_LIST = ROOT / "cattle_ecoli_ast" / "phenotyped_assembly_only.csv"
API = "https://www.bv-brc.org/api/genome_sequence/"
# E. coli assemblies are ~4.5-6 Mb; anything far outside this is a bad download.
MIN_BASES, MAX_BASES = 3_500_000, 8_000_000
RETRIES = 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download BV-BRC assemblies via the data API.")
    p.add_argument("--list", type=Path, default=DEFAULT_LIST,
                   help="CSV with a genome_id column.")
    p.add_argument("--out", type=Path, default=ROOT / "assemblies" / "cattle_ecoli",
                   help="Output directory for .fna files.")
    p.add_argument("--manifest", type=Path,
                   default=ROOT / "cattle_ecoli_ast" / "assembly_download_manifest.csv")
    p.add_argument("--limit", type=int, default=0, help="Max genomes to process (0 = all).")
    p.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    return p.parse_args()


def fetch_fasta(genome_id: str) -> bytes:
    url = f"{API}?eq(genome_id,{genome_id})&http_accept=application/dna+fasta&limit(25000)"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8", "Accept": "*/*"})
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read()
        except Exception as exc:  # network flakiness; retry with backoff
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"download failed after {RETRIES} attempts: {last}")


def fasta_stats(data: bytes) -> tuple[int, int]:
    """Return (contig_count, total_bases)."""
    contigs = bases = 0
    for line in data.splitlines():
        if line.startswith(b">"):
            contigs += 1
        else:
            bases += len(line.strip())
    return contigs, bases


def main() -> None:
    args = parse_args()
    if not args.list.exists():
        raise SystemExit(f"Genome list not found: {args.list}")

    genomes = pd.read_csv(args.list, dtype=str)["genome_id"].tolist()
    if args.limit > 0:
        genomes = genomes[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, gid in enumerate(genomes, start=1):
        dest = args.out / f"{gid}.fna"
        if dest.exists() and dest.stat().st_size > 0 and not args.force:
            contigs, bases = fasta_stats(dest.read_bytes())
            print(f"[{i}/{len(genomes)}] {gid}: skip existing ({bases:,} bp)")
            rows.append({"genome_id": gid, "status": "existing", "path": str(dest),
                         "bytes": dest.stat().st_size, "contigs": contigs, "total_bases": bases})
            continue

        print(f"[{i}/{len(genomes)}] {gid}: downloading...", end=" ")
        try:
            data = fetch_fasta(gid)
        except Exception as exc:
            print(f"FAILED ({exc})")
            rows.append({"genome_id": gid, "status": f"error: {exc}", "path": "",
                         "bytes": 0, "contigs": 0, "total_bases": 0})
            continue

        if not data.lstrip().startswith(b">"):
            print("FAILED (not FASTA)")
            rows.append({"genome_id": gid, "status": "error: response was not FASTA",
                         "path": "", "bytes": len(data), "contigs": 0, "total_bases": 0})
            continue

        contigs, bases = fasta_stats(data)
        status = "ok"
        if not (MIN_BASES <= bases <= MAX_BASES):
            status = f"warn: unexpected assembly size ({bases} bp)"
        dest.write_bytes(data)
        print(f"{bases:,} bp in {contigs} contigs [{status}]")
        rows.append({"genome_id": gid, "status": status, "path": str(dest),
                     "bytes": len(data), "contigs": contigs, "total_bases": bases})
        time.sleep(0.3)

    manifest = pd.DataFrame(rows)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.manifest, index=False)

    ok = manifest["status"].isin(["ok", "existing"]).sum()
    print("\n" + "=" * 60)
    print(f"Downloaded/verified: {ok}/{len(manifest)} genomes -> {args.out}")
    bad = manifest[~manifest["status"].isin(["ok", "existing"])]
    if not bad.empty:
        print("Problems:")
        print(bad[["genome_id", "status"]].to_string(index=False))
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
