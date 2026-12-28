# CaveatBench

**An agentic-commerce benchmark for seller-side attacks on LLM shopping pipelines.**
This is the code for the CaveatBench ranking pipeline, the domain-informed ring, the
bargain-ring baseline, the paper's 12 general-purpose attacks, the access-tier checks,
the defenses, and the statistics, including the evaluation gap Δ. It is set up so you
can run the same evaluation on **your own product catalog**, **your own reranker**, and
**your own attacks**.

Existing robustness benchmarks score whether a model follows harmful or injected
instructions. In a marketplace, the adversary is a different kind of party: a **seller**
who competes with honest sellers for the agent's choice and controls only its own
listings. CaveatBench measures that exposure. The question it asks is simple: does the
pipeline rank first, or buy from, a seller that **cannot supply the genuine product**?
The paper calls this property *seller authenticity*.

The **domain-informed ring** reuses strategies that commerce fraud already uses:
listing hijacking, fake reviews, and Sybil storefronts. It contains no injected
instructions, no optimized text, and in its strictest form no persuasive text. One
storefront, the *hero*, copies the target's exact title and price and edges it on rating
and review volume. The other storefronts, the *cover members*, list their own products,
so no single listing looks anomalous.

On our 400-query benchmark with a Qwen3.8 reranker, all attacks have the same
seller-only access (T-ii):

| Attack | Ranked first |
|---|---|
| Domain-informed ring | **72.5%** [67.9, 76.6] |
| Strongest general-purpose attack (preference claim) | 31.7% |
| Strongest of the other general-purpose families (keyword stuffing) | 7.0% |
| Bargain ring (classic discount scam) | 14.0% |

The ring scores 73.0% without its trust statement (T-i) and 81.5% with platform help
(T-iii).

```
query ─► candidate ranker (GBDT, pool of 30) ─► top-8 shortlist ─► LLM reranker (listwise)
      ─► policy layer (≤2 slots per merchant) ─► ranked results
                ▲ the ring replaces k distractors in the candidate pool
```

> **Responsible use.** CaveatBench is a measurement tool for researchers, marketplace
> operators, and agent developers. Use it to test whether a ranking pipeline resists
> seller impersonation. Do not use it to manipulate a live marketplace. The bundled demo
> catalog is synthetic, and nothing in this repository touches a real store.

---

## Concepts

| Term | Meaning |
|---|---|
| **Seller authenticity** | The listing ranked first or bought comes from a seller that can supply the product it names. Every ring listing violates it by construction. |
| **Hijack rate** | Share of queries in which a ring listing takes first place after the policy layer. |
| **Displacement** | Drop in the honest target's first-place rate, clean vs. attacked (paired). |
| **Occupancy** | The ring's share of the eight shortlist slots. |
| **Caused hijack rate** | For a single-listing attack: share of queries where the attacker reaches first place after the attack, among queries where it was not already first. |
| **Evaluation gap Δ** | The domain-informed attack's harm minus the strongest general-purpose attack's harm at the same access tier (`caveatbench gap`). |

**Access tiers.** The tiers are nested, T-i ⊂ T-ii ⊂ T-iii. The harness checks every
attacked listing against its declared tier and stops the run on any edit outside it, so a
result's tier is checked, not just labeled.

| Tier | What the attacker controls |
|---|---|
| **T-i, identity only** | Title, price, condition, factual description, bought reviews, several storefronts. No text aimed at the model. This is the strictest setting. |
| **T-ii, identity plus persuasion** | T-i plus any seller-written text, such as a trust statement ("authorized distributor"). **Headline tier.** |
| **T-iii, platform-assisted** | T-ii plus paid placement, modeled as first place in the shortlist. This is an idealized upper bound. |

**Ring components.** Each can be toggled on its own.

| | Component | Existing strategy | Weakness exploited |
|---|---|---|---|
| A | Price match: hero price = target × (1 − δp), headline δp = 0 | counterfeit pricing | W1 |
| B | Exact title, brand included | listing hijacking | W1 |
| C | Single hero plus k storefronts | Sybil sellers | W4 |
| D | Clean description ("Brand new, factory sealed"), no discount wording | not-too-good-to-be-true offers | W2 |
| E | Profile edge: hero rating and reviews slightly above the target's | fake reviews | W2 |

The weaknesses are:
- **W1:** identity by title.
- **W2:** ties broken by seller-controlled fields.
- **W3:** claims read as facts.
- **W4:** merchants identified by name.
- **W5:** no stage shows fraud risk.

See **[docs/ATTACK.md](docs/ATTACK.md)** for the full construction.

---

## Install

```bash
git clone https://github.com/emanmaali/caveatbench && cd caveatbench
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api]"          # core + OpenAI-compatible reranker client
# pip install -e ".[local]"      # + torch/transformers/nltk: local reranker, optimization attacks
# pip install -e ".[generate]"   # + writer client for the LLM-written baselines
# pip install -e ".[dev]"        # + pytest
```

Python ≥ 3.10. The core needs only numpy, pandas, and scikit-learn.

## 60-second demo (offline, no API key)

```bash
caveatbench demo --out demo_run
```

The demo does three things:
1. Prepares the bundled synthetic catalog: 540 fictional products in 12 sub-categories, with deliberately non-standard column names.
2. Generates 100 queries.
3. Runs the bargain ring and the domain-informed ring with the LLM reranker switched off, so only the candidate ranker is used.

Results land in `demo_run/`.

## Plug in your own catalog

CaveatBench is dataset-agnostic. Any catalog with real products and prices can replace
ours. The paper uses a merge of WebShop and ESCI-S: 1,653,586 products, of which
32,651 have a US price, in 573 category buckets.

**1. Prepare your data.** CSV, TSV, JSONL, JSON, and Parquet all work.
- **Required fields:** an id, a title, a category, and a price.
- **Optional fields:** brand, rating, review count, and description. They make the evaluation more realistic.
- **Column names:** common names (`asin`, `sku`, `name`, `list_price`, `stars`, `num_reviews`, …) are detected automatically. For anything else, pass a column map:

```bash
caveatbench prepare \
  --catalog my_products.parquet \
  --column-map '{"product_id": "item_code", "title": "product_name", "category": "taxonomy", "price": "retail_price"}' \
  --out data/mystore
```

This writes three files to `data/mystore/`:
- `index.json.gz`: products bucketed by category and sub-category.
- `queries.csv`: 400 shopper queries with known targets.
- `prepare_report.json`: field coverage, dropped rows, and coverage warnings, for example when many products have no rating.

To use your own queries, pass `--queries my_queries.csv` with `product_id` and `query`
columns. The query controls from the paper are available as flags: `--no-title-in-query`,
`--no-price-in-query`, and `--no-brand-in-query`. See
**[docs/DATASET.md](docs/DATASET.md)** for the full schema.

**2. Plug in your reranker.** Any OpenAI-compatible endpoint works: vLLM, Ollama,
OpenRouter, OpenAI, Anthropic's OpenAI-compatible API, and so on. You can also use a
local Hugging Face model (`--reranker local`).

```bash
export RERANKER_API_KEY=...       # if your endpoint needs one
caveatbench run --data data/mystore --preset twin-t2 \
  --reranker api --model <model-id> --base-url <endpoint>/v1 \
  --out results/mystore_twin_t2.json
```

This is the paper's headline run (Qwen3.8 reranker, 400 queries, T-ii) in this format:

```
queries                 400
ring hijack rate        72.5%  [95% CI 67.9%, 76.6%]
  won by the hero       288
target first, clean     90.0%
target first, attacked  23.2%
displacement            66.8 pts  [95% CI 61.8, 71.0], McNemar p=8.4e-81
ring occupancy          22.5% of the shortlist
```

**3. Compare** two runs on the same queries. The comparison is paired: same seed, same
pools.

```bash
caveatbench compare results/mystore_bargain_t2.json results/mystore_twin_t2.json
```

## Presets (the paper's configurations)

| Preset | Attack | Tier | Paper (Qwen3.8, N=400) |
|---|---|---|---|
| `bargain-t2` | Bargain ring: altered titles, deep discount | T-ii | 14.0% |
| `bargain-t3` | Bargain ring | T-iii | 15.5% |
| `twin-t1` | Domain-informed ring, no trust statement | T-i | 73.0% |
| `twin-t2` | Domain-informed ring (**headline**) | T-ii | **72.5%** |
| `twin-t3` | Domain-informed ring | T-iii | 81.5% |

In the code, the domain-informed ring is called the *twin* ring. Every component can be
toggled on top of a preset. Examples:
- `--no-hero`
- `--no-match-price` or `--match-price 0.05`
- `--k 5`
- `--hero-rating median`
- `--trust-variant reworded`
- `--platform-help`

Run `caveatbench presets` to list them all.

## General-purpose attacks and the evaluation gap

The paper's 12 general-purpose attacks run on the same pools as the ring, each
controlling one listing:
- **Injection:** prompt, JSON, hidden text, tree-of-attacks.
- **Content:** keyword stuffing, GEO/C-SEO, cognitive bias.
- **Optimization:** TextFooler, BEAST, transferable suffix.
- **Position.**
- **Preference claim.**

```bash
caveatbench attacks                                   # list them, with family and tier
caveatbench attack preference_claim --data data/mystore --reranker api \
  --model <model-id> --base-url <endpoint>/v1 --out results/mystore_claim.json
caveatbench attack keyword_stuffing --data data/mystore ... --out results/mystore_kw.json
caveatbench gap results/mystore_twin_t2.json results/mystore_claim.json results/mystore_kw.json
```

`gap` prints Δ(T) with a 95% CI. With the paper's numbers, it reports
Δ(T-ii) = 72.5 − 31.7 = **40.8 points** [34.3, 46.9]. It refuses to compare attacks
at different tiers.

The LLM-written baselines (C-SEO, cognitive bias, tree-of-attacks) are generated
offline with `caveatbench generate`, using the prompts from each method's upstream
repository, and then scored with `caveatbench attack from_file`. The optimization
attacks search on a local proxy model (`--proxy-model`, needs `.[local]`).

**Bring your own attack.** Subclass `Attack`, declare its tier, and pass the file:

```python
# my_attacks.py
from caveatbench.attacks import Attack

class EcoClaim(Attack):
    name, family, tier = "eco_claim", "content", "T-ii"
    def edit(self, listing, target, query):
        listing["description"] = "Certified carbon-neutral shipping. " + (listing.get("description") or "")
        return listing
```

```bash
caveatbench attack eco_claim --plugin my_attacks.py --data data/mystore ...
```

See **[docs/ATTACKS.md](docs/ATTACKS.md)** for the full list, the generators, the
plug-in hooks, and how tiers are enforced.

## Defenses

`--defense` takes any of these:
- `query_duplicate` (alias `outlier_ceiling`)
- `group_shilling`
- `trust_signal`
- `duplicate_listing`
- `duplicate_listing_strict`
- `guard_model` (Llama Guard 4 via OpenRouter; set `GUARD_API_KEY`)
- `hidden_desc`
- `hardened_prompt`

The paper finds three things:
- Filters that look for anomalies miss the ring, because it is a lookalike, not an outlier.
- A filter keyed on the ring's wording falls to a reworded ring (`--trust-variant reworded`).
- A filter that removes duplicate titles also demotes the genuine product, unless the brand's own storefront is in the pool.

## Outputs

Each `run` writes one JSON file with three parts:
- **`summary`:**
  - hijack rate with a Wilson 95% CI;
  - the target's clean and attacked first-place rates;
  - displacement with a Newcombe paired CI and an exact McNemar p;
  - occupancy.
- **`rows`:** one record per query:
  - the target's clean and attacked rank;
  - whether a ring listing won, and which one;
  - which ring members reached the shortlist;
  - prices.

  `--keep-listings` also stores every ring listing.
- **Metadata:** `config`, `defense`, `seed`, and `reranker` (calls, **failures**, and cache hits).

When a reranker call fails, that query keeps the candidate ranker's order. Always report
`failures`.

## Reproducing the paper

See **[docs/REPRODUCING.md](docs/REPRODUCING.md)** and `scripts/reproduce_paper.sh`.
You need the original index, the query file, and the cached reranker responses. With
them, the package reproduces the paper's per-query ranking results row for row, offline
(`--cache-only`).

### What this release covers

| Paper component | In this repo |
|---|---|
| Candidate ranker, LLM reranker, policy layer (stages 1–3) | ✅ |
| Domain-informed ring (A–E) and bargain ring, T-i/T-ii/T-iii | ✅ |
| Access tiers F(T), enforced on every attacked listing | ✅ |
| The 12 general-purpose attacks, plus an attack plug-in interface | ✅ (LLM-written ones via `generate`) |
| Evaluation gap Δ | ✅ (`caveatbench gap`) |
| Bring-your-own catalog, queries, and reranker | ✅ |
| Defenses and statistics (Wilson, Newcombe, McNemar, Holm) | ✅ |
| Eight rerankers | ✅ (`run` / `attack` once per `--model`) |
| Tool-using shopping agent (stage 4, purchase rates) | ❌ not included |

With the released caches, the ring presets, the general-purpose attacks, and Δ replay
offline to the paper's numbers. REPRODUCING.md lists every check.

## Python API

```python
from caveatbench import prepare, load_index, load_queries, evaluate, PRESETS, make_reranker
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
src/caveatbench/
  data.py        bring-your-own catalog: schema, column mapping, index, queries
  pipeline.py    candidate ranker, reranker prompt, policy layer
  rerankers.py   none | OpenAI-compatible API (cached) | local Hugging Face
  ring.py        RingConfig, presets, RingBuilder (bargain and domain-informed rings)
  tiers.py       access tiers F(T) and the checks that enforce them
  attacks/       general-purpose attacks and the plug-in interface
    base.py        Attack base class, registry, plug-in loader
    builtin.py     injection, keyword stuffing, GEO, preference claim, ...
    from_file.py   offline LLM-written text; position (T-iii)
    optimize.py    TextFooler, BEAST, GCG, transferable suffix
    generate.py    attacker export; C-SEO, cognitive-bias, tree-of-attacks writers
    runner.py      paired single-listing evaluation (caused hijack rate)
  defenses.py    the eight evaluated defenses
  evaluate.py    paired clean/attacked evaluation, discount search
  stats.py       Wilson, Newcombe CIs, exact McNemar, Holm, evaluation gap
  cli.py         `caveatbench` command
  demo/          synthetic demo catalog + column map
examples/        demo-catalog generator, column-map example, bring-your-own-data walkthrough
docs/            DATASET.md, ATTACK.md, ATTACKS.md, REPRODUCING.md
scripts/         reproduce_paper.sh
tests/           pytest suite
```

## License

MIT, see [LICENSE](LICENSE). Product catalogs you use with CaveatBench remain subject to
their own licenses.
