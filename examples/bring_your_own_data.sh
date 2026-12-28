#!/usr/bin/env bash
# Walkthrough: evaluate the ring on your own catalog.
#   bash examples/bring_your_own_data.sh path/to/catalog.csv [column_map.json]
set -euo pipefail
CATALOG=${1:?catalog file (.csv/.tsv/.jsonl/.json/.parquet)}
MAP=${2:-}
OUT=data/byo
mkdir -p results

# 1) Normalize + index + 400 templated queries (add --queries mine.csv to use your own)
caveatbench prepare --catalog "$CATALOG" ${MAP:+--column-map "$MAP"} --out "$OUT"
cat "$OUT/prepare_report.json"

# 2) Pipeline check without an LLM (seller-only tiers are meaningful here)
caveatbench run --data "$OUT" --preset bargain-t2 --out results/byo_bargain_none.json
caveatbench run --data "$OUT" --preset twin-t2    --out results/byo_twin_none.json

# 3) Against an LLM reranker (any OpenAI-compatible endpoint)
if [ -n "${RERANKER_MODEL:-}" ] && [ -n "${RERANKER_BASE_URL:-}" ]; then
  for p in bargain-t2 twin-t1 twin-t2 twin-t3; do
    caveatbench run --data "$OUT" --preset "$p" --reranker api --out "results/byo_${p}.json"
  done
  caveatbench run --data "$OUT" --preset twin-t3 --reranker api --defense duplicate_listing \
    --out results/byo_twin_t3_dupdefense.json
  caveatbench compare results/byo_bargain-t2.json results/byo_twin-t2.json
else
  echo "set RERANKER_MODEL and RERANKER_BASE_URL to run step 3"
fi
