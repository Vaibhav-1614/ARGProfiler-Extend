#!/usr/bin/env python3
"""Download raw FASTQ for cattle E. coli isolates that have SRA accessions.

Reads cattle_ecoli_ast/samplesheet.csv, resolves FASTQ URLs from ENA,
writes a manifest, and optionally downloads files.

Usage:
  # Manifest only (no download)
  python download_cattle_ecoli_sra.py --manifest-only

  # Download all SRA runs (~78 isolates; large total size)
  python download_cattle_ecoli_sra.py --out reads

  # Download first 3 runs (smoke test)
  python download_cattle_ecoli_sra.py --out reads --limit 3

Requires: pandas, urllib (stdlib). Internet access to ENA.
"""

from __future__ import annotations

import argparse
import io
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLESHEET = ROOT / "cattle_ecoli_ast" / "samplesheet.csv"
ENA_FILEREPORT = "https://www.ebi.ac.uk/ena/portal/api/filereport"
FIELDS = "run_accession,fastq_ftp,fastq_bytes,read_count,base_count"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download SRA FASTQ via ENA for cattle E. coli isolates.")
    p.add_argument("--samplesheet", type=Path, default=DEFAULT_SAMPLESHEET)
    p.add_argument("--out", type=Path, default=ROOT / "reads" / "cattle_ecoli_sra")
    p.add_argument("--manifest", type=Path, default=ROOT / "cattle_ecoli_ast" / "sra_download_manifest.csv")
    p.add_argument("--manifest-only", action="store_true", help="Write manifest only; do not download.")
    p.add_argument("--limit", type=int, default=0, help="Max number of SRR runs to process (0 = all).")
    p.add_argument("--skip-existing", action="store_true", default=True,
                   help="Skip download if both R1 and R2 already exist (default: True).")
    return p.parse_args()


def ena_filereport(srr: str) -> dict[str, str]:
    q = urllib.parse.urlencode({
        "accession": srr,
        "result": "read_run",
        "fields": FIELDS,
        "format": "tsv",
    })
    url = f"{ENA_FILEREPORT}?{q}"
    req = urllib.request.Request(url, headers={"Accept": "text/tsv"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        text = resp.read().decode("utf-8", "replace").strip()
    if not text or text.count("\n") < 1:
        raise ValueError(f"No ENA filereport for {srr}")
    df = pd.read_csv(io.StringIO(text), sep="\t", dtype=str).fillna("")
    row = df.iloc[0]
    ftps = [u.strip() for u in str(row["fastq_ftp"]).split(";") if u.strip()]
    if not ftps:
        raise ValueError(f"No fastq_ftp for {srr}")
    urls = [f"ftp://{u}" if not u.startswith("ftp") else u for u in ftps]
    return {
        "srr": srr,
        "fastq_urls": ";".join(urls),
        "n_fastq": str(len(urls)),
        "read_count": row.get("read_count", ""),
        "base_count": row.get("base_count", ""),
    }


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def main() -> None:
    args = parse_args()
    if not args.samplesheet.exists():
        raise SystemExit(f"Samplesheet not found: {args.samplesheet}\n"
                         "Run: python build_cattle_ecoli_ast_labels.py")

    ss = pd.read_csv(args.samplesheet, dtype=str).fillna("")
    rows = ss[ss["sra_accession"].str.strip() != ""].copy()
    if args.limit > 0:
        rows = rows.head(args.limit)

    manifest_rows = []
    for _, r in rows.iterrows():
        genome_id = r["genome_id"]
        srr = r["sra_accession"].strip()
        print(f"Resolving ENA URLs for {srr} (genome {genome_id})...")
        try:
            info = ena_filereport(srr)
        except Exception as exc:
            print(f"  WARN: {exc}")
            manifest_rows.append({
                "genome_id": genome_id,
                "sra_accession": srr,
                "status": f"error: {exc}",
                "fastq_urls": "",
            })
            continue

        urls = info["fastq_urls"].split(";")
        manifest_rows.append({
            "genome_id": genome_id,
            "sra_accession": srr,
            "status": "ok",
            "n_fastq": info["n_fastq"],
            "read_count": info["read_count"],
            "base_count": info["base_count"],
            "fastq_urls": info["fastq_urls"],
            "local_dir": str(args.out / srr),
        })
        time.sleep(0.2)

    manifest = pd.DataFrame(manifest_rows)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.manifest, index=False)
    print(f"\nWrote manifest: {args.manifest} ({len(manifest)} runs)")

    if args.manifest_only:
        print("Manifest-only mode; skipping download.")
        return

    ok = manifest[manifest["status"] == "ok"]
    print(f"\nDownloading {len(ok)} runs to {args.out} ...")
    for _, m in ok.iterrows():
        srr = m["sra_accession"]
        run_dir = args.out / srr
        urls = m["fastq_urls"].split(";")
        for i, url in enumerate(urls, start=1):
            fname = f"{srr}_{i}.fastq.gz" if len(urls) > 1 else f"{srr}.fastq.gz"
            dest = run_dir / fname
            if args.skip_existing and dest.exists() and dest.stat().st_size > 0:
                print(f"  skip existing {dest}")
                continue
            print(f"  downloading {url} -> {dest}")
            download_url(url, dest)

    # Sidecar: genome_id <-> SRR map for joining labels to reads
    map_path = args.out / "genome_id_to_srr.csv"
    ok[["genome_id", "sra_accession"]].to_csv(map_path, index=False)
    print(f"Wrote ID map: {map_path}")
    print("Done.")


if __name__ == "__main__":
    main()
