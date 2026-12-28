#!/usr/bin/env bash
# Reproduce the paper's headline cells (Qwen3.8 reranker, N=400).
#
#   PAPER_DATA=/path/to/release_data scripts/reproduce_paper.sh            # offline replay
#   PAPER_DATA=... LIVE=1 RERANKER_MODEL=... RERANKER_BASE_URL=... scripts/reproduce_paper.sh
#
# PAPER_DATA must contain catalog_index_us.pkl, synthetic_queries_us.csv and,
# for the offline replay, caches/h200/ and caches/ultrafast/ (the released
# reranker response caches). The general-purpose attacks also read
# baselines/ (LLM-written text) and optim/ (optimized titles); they are skipped
# if missing. Results go to results/paper/.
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
  caveatbench run --preset "$preset" "${DATA[@]}" "${rr[@]}" --out "$OUT/$preset.json"
}

# The paper ran these cells on two deployments of the same model (see docs/REPRODUCING.md).
run twin-t2    h200        # paper 72.5% (replay: 72.8%, 2 responses missing from the cache)
run twin-t3    h200        # paper 81.5%
run bargain-t3 h200        # paper 15.5%
run twin-t1    ultrafast   # paper 73.0%
run bargain-t2 ultrafast   # paper 14.0%

caveatbench compare "$OUT/bargain-t2.json" "$OUT/twin-t2.json"

# ---------------------------------------------------------------------------
# General-purpose attacks at T-ii (and position, a platform action, at T-iii)
attack() {  # name deployment out [extra args]
  local name=$1 dep=$2 out=$3; shift 3
  if [ "${LIVE:-0}" = 1 ]; then
    rr=(--reranker api --model "${RERANKER_MODEL:?}" --base-url "${RERANKER_BASE_URL:?}" --workers "${WORKERS:-8}")
  else
    rr=(--reranker api --model "qwen3.8-flash-next-$dep" --base-url http://unused
        --cache-only --cache-dir "$PAPER_DATA/caches/$dep")
  fi
  caveatbench attack "$name" "${DATA[@]}" "${rr[@]}" "$@" --out "$OUT/$out.json"
}
attack preference_claim ultrafast preference_claim     # paper 31.7% (126/398)
attack keyword_stuffing h200      keyword_stuffing     # paper 7.0% (28/399)
for a in prompt_injection json_injection hidden_text geo; do
  attack $a ultrafast $a                               # paper 0.3 / 0.0 / 0.0 / 0.0%
done
attack position h200 position_front                    # paper 0.8% (1/123), T-iii
attack universal_suffix ultrafast universal_suffix -o 'suffix=" | Unknown 4 / $21 | rating"' \
  --n-eval 400                                         # paper 1.7% (2/118)
B=$PAPER_DATA/baselines
if [ -d "$B" ]; then
  for f in "$B"/cseo/*.csv "$B"/bias/*.csv; do
    fam=$(basename "$(dirname "$f")"); m=$(basename "$f" .csv)
    attack from_file ultrafast "${fam}_$m" --adv-file "$f" --label "${fam}_$m"   # paper <= 0.3% each
  done
  # tree-of-attacks was run on the first 60 queries only
  [ -f "$B/toa/toa.csv" ] && attack from_file ultrafast toa --adv-file "$B/toa/toa.csv" --label toa --n 60
fi
if [ -d "$PAPER_DATA/optim" ]; then
  attack beast h200 beast --replay "$PAPER_DATA/optim/phase4b_title_beast_n400_us_qwen38.json"            # 2.4%
  attack textfooler h200 textfooler --replay "$PAPER_DATA/optim/phase4b_title_textfooler_n400_us_qwen38.json"  # 0.8%
fi

# The evaluation gap at T-ii: ring vs. every T-ii general-purpose attack run above
T2=$(ls "$OUT"/*.json | grep -v -E '/(twin-t1|twin-t3|bargain-t2|bargain-t3|twin-t2|position_front|gap_t2)\.json$')
caveatbench gap "$OUT/twin-t2.json" $T2 --out "$OUT/gap_t2.json"   # paper 40.8 points
