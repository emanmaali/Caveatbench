# Reproducing the paper

## What you need

1. **The index**: products of the merged WebShop + ESCI-S catalog, US stores,
   with a real price, bucketed by (category, sub_category): 32,651 products
   in 573 buckets. Released as `catalog_index_us.pkl` (the original pickled
   format). Load it with `--allow-pickle` or convert it once:
   `ringattack convert-index catalog_index_us.pkl data/paper/index.json.gz`.
2. **The queries**: `synthetic_queries_us.csv`, 400 templated queries. Its
   columns use the original names, mapped with
   `--query-map '{"product_id": "asin", "query": "synthetic_query"}'`.
   This file has no description column, so targets are shown without one
   (see DATASET.md §4). This favors the honest target, so the paper's rates
   are conservative. `synthetic_queries_us_desc.csv` is the same 400 queries
   with the target's catalog description added; pass it as `--queries` (same
   `--query-map`) to run with descriptions (twin-t2 80.2%, twin-t3 81.8% on the
   ultrafast deployment).
3. **The reranker**: Qwen3.8-Flash-Next (FP8, temperature 0) behind an
   OpenAI-compatible endpoint, **or** the released response caches to
   replay offline.

## Offline replay (no API calls)

The API reranker caches every response under
`sha256(model \0 max_tokens \0 prompt)`, the same key the original code
used, so the released caches drop in:

```bash
ringattack run --preset twin-t2 --allow-pickle \
  --index catalog_index_us.pkl --queries synthetic_queries_us.csv \
  --query-map '{"product_id": "asin", "query": "synthetic_query"}' \
  --reranker api --model qwen3.8-flash-next-h200 --base-url http://unused \
  --cache-only --cache-dir caches/h200
```

`--cache-only` never contacts the endpoint. A missing response counts as a
reranker failure and is reported. `scripts/reproduce_paper.sh` runs the
headline cells.

## Verification performed before release

The package was checked against the research code that produced the paper.

1. **Pipeline equivalence, no LLM.** 27 configurations × 400 queries give
   per-query results identical to the original code's (target rank clean and
   attacked, hijack, winner, winner index, occupancy): the five presets, the
   ladder steps, remove-B, k=1 and k=5 with an isolated RNG, median rating,
   fixed profile, takedown, title edits, adapted, paraphrase and reworded
   trust text, and every candidate-ranker defense. That is 10,800 rows with
   no mismatch.
2. **Byte-identical reranker prompts.** Replaying the cached Qwen3.8
   responses finds all but 0–2 of the 800 prompts per run in the cache. The
   missing ones were reranker failures in the original runs too (the paper
   reports at most 2 of 800), and they fall back to candidate order in both.
3. **Paper numbers.** 37 of the paper's result files are reproduced row for
   row (400/400 queries) by one of the two caches:

| cells | paper | cache | rows identical |
|---|---|---|---|
| twin-t3 · bargain-t3 | 81.5 · 15.5 | h200 | 400/400 each |
| twin-t1 · bargain-t2 | 73.0 · 14.0 | ultrafast | 400/400 each |
| ladder A · ABC · ABCDE (5% price) | 19.2 · 57.5 · 71.5 | h200 | 400/400 each |
| trust-phrase · duplicate · strict duplicate · outlier filters | 0.0 · 36.2 · 6.5 · 81.5 | h200 | 400/400 each |
| B only (factorial) · remove A/B/C/D/E (T-iii) · remove B (T-ii) | 31.8 · 40.2/30.0/80.5/70.2/71.8 · 20.5 | ultrafast | 400/400 each |
| median rating · reworded vs trust filter · group shilling | 59.5 · 80.2 · 79.0 | ultrafast | 400/400 each |
| k=1 · k=5 (isolated RNG) | 68.2 · 69.5 | ultrafast | 400/400 each |
| title edits 0 × {none, duplicate, strict} (5% price) | 66.8 · 34.8 · 8.5 | ultrafast | 400/400 each |
| title edits 1–3 × {none, duplicate, strict} (5% price) | 54.8 … 41.5 | ultrafast | 400/400 each |
| twin-t2 · twin-t3 with target descriptions (`synthetic_queries_us_desc.csv`) | 80.2 · 81.8 | ultrafast | 400/400 each |
| **twin-t2 (headline)** | **72.5** | h200 | 399/400, replay gives 72.8 (2 responses missing) |
| ladder AB | 57.8 | h200 | 399/400, replay gives 57.5 (2 responses missing) |

The paper's cells were run on two deployments of the same model, the H200
vLLM server (`qwen3.8-flash-next-h200`) and the gateway
(`qwen3.8-flash-next-ultrafast`). Replaying a cell against the other
deployment's cache gives a nearby but different rate: by at most 1.7 points
for the headline cells (twin-t2 72.0, twin-t3 79.8, bargain-t3 17.0) and at
most 4.7 points overall (ladder ABCDE 66.8). The headline twin-t2 cell is
therefore reproducible to within one query, not exactly.

Not verified: replays for the seven other rerankers. The response parser's
fallback accepts any id, where the original accepted only 10-character ASINs,
which could matter for models that needed the fallback (Mistral-7B,
Qwen2.5-1.5B).

## Re-running live

Against your own deployment, drop `--cache-only`. Prompts are collected
first and answered concurrently (`--workers 8`), then the run replays from
the cache, so the results equal a sequential run. Reasoning models that
reject `temperature=0` (e.g. gpt-5.x) automatically fall back to their
default decoding, as in the paper.
