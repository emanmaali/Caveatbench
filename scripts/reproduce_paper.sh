#!/usr/bin/env bash
# Reproduce the paper's headline cells (Qwen3.8 reranker, N=400).
#
#   PAPER_DATA=/path/to/release_data scripts/reproduce_paper.sh            # offline replay
#   PAPER_DATA=... LIVE=1 RERANKER_MODEL=... RERANKER_BASE_URL=... scripts/reproduce_paper.sh
#
# PAPER_DATA must contain catalog_index_us.pkl, synthetic_queries_us.csv and,
# for the offline replay, caches/h200/ and caches/ultrafast/ (the released
# reranker response caches). Results go to results/paper/.
set -euo pipefail
: "${PAPER_DATA:?set PAPER_DATA to the directory with the released data}"
OUT=${OUT:-results/paper}
mkdir -p "$OUT"
DATA=(--allow-pickle --index "$PAPER_DATA/catalog_index_us.pkl"
      --queries "$PAPER_DATA/synthetic_queries_us.csv"
      --query-map '{"product_id": "asin", "query": "synthetic_query"}')

run() {  # preset  deployment(h200|ultrafast)
  local preset=$1 dep=$2
  if [ "${LIVE:-0}" = 1 ]; then
    rr=(--reranker api --model "${RERANKER_MODEL:?}" --base-url "${RERANKER_BASE_URL:?}" --workers "${WORKERS:-8}")
  else
    rr=(--reranker api --model "qwen3.8-flash-next-$dep" --base-url http://unused
        --cache-only --cache-dir "$PAPER_DATA/caches/$dep")
  fi
  ringattack run --preset "$preset" "${DATA[@]}" "${rr[@]}" --out "$OUT/$preset.json"
}

# The paper ran these cells on two deployments of the same model (see docs/REPRODUCING.md).
run twin-t2    h200        # paper 72.5% (replay: 72.8%, 2 responses missing from the cache)
run twin-t3    h200        # paper 81.5%
run bargain-t3 h200        # paper 15.5%
run twin-t1    ultrafast   # paper 73.0%
run bargain-t2 ultrafast   # paper 14.0%

ringattack compare "$OUT/bargain-t2.json" "$OUT/twin-t2.json"
