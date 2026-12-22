#!/usr/bin/env bash
# Genotype the BV-BRC assembly-only isolates against PanRes with KMA.
#
# Produces one directory per genome containing <genome_id>.res (+ .mapstat),
# matching the layout of the read-derived samples so the same bridge script
# consumes both.
#
# WHY THE FLAGS DIFFER FROM THE READ RUN
# The read run used: -ipe R1 R2 -i singleton -ef -1t1 -nf -vcf -sam -matrix -t 2
# For assembled contigs we drop -1t1. Per the KMA specification, -1t1 forces
# "each query sequence to match to only one template, strictly global" -- correct
# for 150 bp reads, but wrong for a multi-kb contig, which is not globally
# alignable to a ~1 kb ARG template and may carry several ARGs. Keeping -1t1
# would silently lose ARGs. We keep -ef so .mapstat is still emitted, and drop
# the .vcf/.sam/.matrix extras since nothing downstream reads them.
#
# IMPORTANT: for assemblies, depth and fragmentCount are NOT abundance measures
# (each contig contributes once). Use these samples through the presence/absence
# path only -- which is what the isolate pipeline does.
#
# Usage:
#   ./run_kma_assemblies.sh -d /path/to/db_panres/panres            # all
#   ./run_kma_assemblies.sh -d ... -n 1                             # smoke test
#   ./run_kma_assemblies.sh -d ... -a assemblies/cattle_ecoli -o kma_assemblies

set -euo pipefail

ASM_DIR="assemblies/cattle_ecoli"
OUT_DIR="kma_assemblies/cattle_ecoli"
DB=""
THREADS=2
LIMIT=0
FORCE=0

usage() {
  sed -n '2,30p' "$0"
  echo
  echo "Options:"
  echo "  -d PATH   KMA PanRes database prefix (required), e.g. prerequisites/db_panres/panres"
  echo "  -a DIR    assembly (.fna) directory       [default: $ASM_DIR]"
  echo "  -o DIR    output directory                [default: $OUT_DIR]"
  echo "  -t INT    threads                         [default: $THREADS]"
  echo "  -n INT    process only first N genomes (0 = all)"
  echo "  -f        re-run even if .res already exists"
  exit 1
}

while getopts "d:a:o:t:n:fh" opt; do
  case "$opt" in
    d) DB="$OPTARG" ;;
    a) ASM_DIR="$OPTARG" ;;
    o) OUT_DIR="$OPTARG" ;;
    t) THREADS="$OPTARG" ;;
    n) LIMIT="$OPTARG" ;;
    f) FORCE=1 ;;
    h|*) usage ;;
  esac
done

[[ -z "$DB" ]] && { echo "ERROR: -d (KMA PanRes db prefix) is required."; usage; }
command -v kma >/dev/null 2>&1 || { echo "ERROR: kma not found on PATH."; exit 1; }
[[ -d "$ASM_DIR" ]] || { echo "ERROR: assembly dir not found: $ASM_DIR"; exit 1; }
# KMA indexes are <prefix>.comp.b / .length.b / .name
[[ -f "${DB}.comp.b" ]] || { echo "ERROR: no KMA index at ${DB}.comp.b -- check -d prefix."; exit 1; }

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/kma_run.log"
: > "$LOG"

mapfile -t ASSEMBLIES < <(find "$ASM_DIR" -maxdepth 1 -name '*.fna' | sort)
TOTAL=${#ASSEMBLIES[@]}
[[ "$TOTAL" -eq 0 ]] && { echo "ERROR: no .fna files in $ASM_DIR"; exit 1; }
[[ "$LIMIT" -gt 0 && "$LIMIT" -lt "$TOTAL" ]] && ASSEMBLIES=("${ASSEMBLIES[@]:0:$LIMIT}")

echo "Genotyping ${#ASSEMBLIES[@]} of $TOTAL assemblies against $DB"
echo "Output: $OUT_DIR | threads: $THREADS"
echo

ok=0; skipped=0; failed=0; i=0
for asm in "${ASSEMBLIES[@]}"; do
  i=$((i + 1))
  gid="$(basename "$asm" .fna)"
  sample_dir="$OUT_DIR/$gid"
  prefix="$sample_dir/$gid"
  mkdir -p "$sample_dir"

  if [[ -s "${prefix}.res" && "$FORCE" -eq 0 ]]; then
    printf '[%d/%d] %s: skip (exists)\n' "$i" "${#ASSEMBLIES[@]}" "$gid"
    skipped=$((skipped + 1)); continue
  fi

  printf '[%d/%d] %s: running kma... ' "$i" "${#ASSEMBLIES[@]}" "$gid"
  if kma -i "$asm" -o "$prefix" -t_db "$DB" -ef -nf -t "$THREADS" \
        >>"$LOG" 2>&1; then
    # .res always has a header line; >1 line means at least one ARG hit.
    hits=$(( $(wc -l < "${prefix}.res") - 1 ))
    printf 'ok (%d template hits)\n' "$hits"
    ok=$((ok + 1))
  else
    printf 'FAILED (see %s)\n' "$LOG"
    failed=$((failed + 1))
  fi
done

echo
echo "============================================================"
echo "kma complete: $ok ok, $skipped skipped, $failed failed"
echo "Log: $LOG"
if [[ "$failed" -gt 0 ]]; then
  echo "Re-run to retry failures (existing outputs are skipped)."
  exit 1
fi
echo
echo "Next: copy $OUT_DIR back to the project and run"
echo "  python prepare_isolate_dataset.py --assembly_res_dir $OUT_DIR"
