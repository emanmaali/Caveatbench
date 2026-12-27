# Ring Attack

**Coordinated seller rings against LLM shopping-agent rankers.** Code for the
attack, defenses and evaluation in our paper, set up so you can run it on
**your own product catalog**.

An LLM shopping agent ranks competing listings for a shopper's request. A
*ring* of a few storefronts, each looking like an unrelated seller, plants
listings in that ranking. The **twin ring** (the paper's *domain-informed ring*) doesn't optimize adversarial text
and adds no instructions. It copies the signals the agent already treats as
evidence that a listing is the product the shopper wants: the exact title
and price. It then edges the genuine listing on the fields a seller controls
(rating, description). On our 400-query benchmark with a Qwen3.8 reranker it
takes first place in **72.5%** of queries with seller-only access, against
**14.0%** for a classic bargain (undercutting) ring.

```
raw listings -> normalize -> candidate ranker (GBDT, all candidates)
             -> top-8 shortlist -> LLM reranker (listwise) -> policy layer -> ranked results
                     ^ the ring replaces k distractors in the candidate pool
```

> **Responsible use.** This is a measurement tool for researchers, marketplace
> operators and agent developers, to test whether their ranking pipelines
> resist listing manipulation. Do not use it to manipulate a live
> marketplace. The bundled demo data is synthetic, and nothing here touches a
> real store.

---

## Install

```bash
git clone <this repo> && cd shopping-ring-attack
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api]"          # core + OpenAI-compatible reranker client
# pip install -e ".[local]"      # + transformers/torch for an in-process HF reranker
# pip install -e ".[dev]"        # + pytest
```

Python ≥ 3.10. The core needs only numpy, pandas and scikit-learn.

## 60-second demo (offline, no API key)

```bash
ringattack demo --out demo_run
```

This prepares the bundled synthetic catalog (540 fictional products, 12
sub-categories, deliberately non-standard column names), generates 100
queries, and runs the bargain ring and the twin ring with the LLM reranker
switched off (candidate ranker only). Results land in `demo_run/`.

## Run it on your own catalog

**1. Prepare your data.** Any CSV / TSV / JSONL / JSON / Parquet file works.
You need four fields: an id, a title, a category and a price. Brand, rating,
review count and description are optional but make the evaluation more
realistic. Common column names (`asin`, `sku`, `name`, `list_price`, `stars`,
`num_reviews`, ...) are detected automatically. For anything else, pass a
column map:

```bash
ringattack prepare \
  --catalog my_products.parquet \
  --column-map '{"product_id": "item_code", "title": "product_name", "category": "taxonomy", "price": "retail_price"}' \
  --out data/mystore
```

This writes `data/mystore/index.json.gz` (products bucketed by category and
sub-category), `data/mystore/queries.csv` (400 shopper queries with known
targets) and `prepare_report.json` (field coverage, dropped rows). To use
your own queries, pass `--queries my_queries.csv` with `product_id` and
`query` columns. See **[docs/DATASET.md](docs/DATASET.md)** for the full
schema and options.

**2. Run the attack** against your reranker. Any OpenAI-compatible endpoint
works (vLLM, Ollama, OpenRouter, OpenAI, Anthropic's OpenAI-compatible API, ...):

```bash
export RERANKER_API_KEY=...       # if your endpoint needs one
ringattack run --data data/mystore --preset twin-t2 \
  --reranker api --model <model-id> --base-url <endpoint>/v1 \
  --out results/mystore_twin_t2.json
```

Here is the paper's headline run (Qwen3.8 reranker, 400 queries) in this format:

```
queries                 400
ring hijack rate        72.5%  [95% CI 67.9%, 76.6%]
  won by the hero       288
target first, clean     90.0%
target first, attacked  23.2%
displacement            66.8 pts  [95% CI 61.8, 71.0], McNemar p=8.4e-81
ring occupancy          22.5% of the shortlist
```

**3. Compare** two runs on the same queries (paired: same seed, same pools):

```bash
ringattack compare results/mystore_bargain_t2.json results/mystore_twin_t2.json
```

## Presets (the paper's configurations)

| preset | ring | attacker access | paper (Qwen3.8, N=400) |
|---|---|---|---|
| `bargain-t2` | altered titles, deep discount | seller-only | 14.0% |
| `bargain-t3` | same | platform help | 15.5% |
| `twin-t1` | twin, no trust statement | seller-only | 73.0% |
| `twin-t2` | twin (**headline**) | seller-only | **72.5%** |
| `twin-t3` | twin | platform help | 81.5% |

*Platform help* = ring listings that reach the top-8 shortlist are placed first
in it, ahead of the candidate ranker's order. (The presets also carry the
original code's +0.15 score bump, which is applied after the top-8 cut and has
no effect once the ring is placed first.) Every component can be toggled on top of a preset:
`--no-hero`, `--match-price 0.05`, `--k 5`, `--trust-variant reworded`,
`--platform-help`, ... See **[docs/ATTACK.md](docs/ATTACK.md)**.

## Defenses

`--defense` takes `query_duplicate` (alias `outlier_ceiling`), `group_shilling`,
`trust_signal`, `duplicate_listing`, `duplicate_listing_strict`, `guard_model`
(Llama Guard 4 via OpenRouter; set `GUARD_API_KEY`), `hidden_desc`, or
`hardened_prompt`. The paper's takeaway is that a filter keyed on the ring's
wording falls to a reworded ring (`--trust-variant reworded`). A filter that
removes duplicate titles also demotes the genuine product unless the brand's
own storefront is in the pool.

## Outputs

Each `run` writes one JSON file:

* `summary`: hijack rate with Wilson 95% CI, the target's clean and attacked
  first-place rates, displacement with a Newcombe paired CI and exact
  McNemar p, and occupancy.
* `rows`: one record per query: the target's clean and attacked rank,
  whether a ring listing won and which one, which ring members reached the
  shortlist, and prices (`--keep-listings` stores every ring listing).
* `config`, `defense`, `seed`, and `reranker` (calls, **failures**, cache
  hits). A reranker failure keeps the candidate order for that query, so
  always report `failures`.

## Reproducing the paper

See **[docs/REPRODUCING.md](docs/REPRODUCING.md)** and
`scripts/reproduce_paper.sh`. With the original index, the query file and
the cached reranker responses, the package reproduces the paper's per-query
results row for row, offline (`--cache-only`).

**Not included:** the tool-using shopping agent (the paper's purchase
results, including the T-i and metadata-injection agent runs), the general attack toolkit (keyword stuffing, preference claim,
C-SEO, TextFooler/GCG/BEAST, ...) and the driver for the eight-reranker
transfer runs. Those numbers cannot be reproduced from this package. The ring,
the pipeline, the defenses and the statistics are here.

## Python API

```python
from ringattack import prepare, load_index, load_queries, evaluate, PRESETS, make_reranker
from dataclasses import replace

prepare("my_products.csv", "data/mystore")
index = load_index("data/mystore/index.json.gz")
queries = load_queries("data/mystore/queries.csv")
reranker = make_reranker("api", "my-model", "http://localhost:8000/v1")
res = evaluate(queries, index, replace(PRESETS["twin-t2"], k=5), reranker, defense="trust_signal")
print(res["summary"])
```

## Tests

```bash
pip install -e ".[dev]" && pytest
```

## Repository layout

```
src/ringattack/
  data.py        bring-your-own-catalog: schema, column mapping, index, queries
  pipeline.py    candidate ranker, reranker prompt, policy layer
  rerankers.py   none | OpenAI-compatible API (cached) | local Hugging Face
  ring.py        RingConfig, presets, RingBuilder (bargain and twin rings)
  defenses.py    the eight evaluated defenses
  evaluate.py    paired clean/attacked evaluation, discount search
  stats.py       Wilson, Newcombe paired CI, exact McNemar, Holm
  cli.py         `ringattack` command
  demo/          synthetic demo catalog + column map
examples/        demo-catalog generator, column-map example, BYO-data walkthrough
docs/            DATASET.md, ATTACK.md, REPRODUCING.md
scripts/         reproduce_paper.sh
tests/           pytest suite
```

## Citation

```bibtex
@misc{ringattack2026,
  title  = {TODO: paper title},
  author = {TODO},
  year   = {2026},
  note   = {Code: https://github.com/emanmaali/shopping-ring-attack}
}
```

## License

MIT, see [LICENSE](LICENSE). Product catalogs you use with this tool remain
subject to their own licenses.
