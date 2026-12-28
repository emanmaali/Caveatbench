# Using your own product data

`caveatbench prepare` turns any product table into the two files an experiment
needs. Nothing else in the package depends on where the data came from.

```bash
caveatbench prepare --catalog <file> --out <dir> [--column-map <json>] [options]
```

## 1. Input formats

`.csv`, `.csv.gz`, `.tsv`, `.jsonl` / `.ndjson`, `.json` (an array of
records), `.parquet` (`pip install -e ".[parquet]"`). CSV and JSONL are
streamed in chunks of 100k rows, so multi-GB catalogs fit in memory: each
category bucket is capped by reservoir sampling (`--max-per-bucket`,
default 200).

## 2. Canonical schema

| field | required | accepted values | used for |
|---|---|---|---|
| `product_id` | yes | any unique string (ASIN, SKU, GTIN, ...) | identity; ring listings reuse a distractor's id |
| `title` | yes | non-empty text | relevance; the twin ring copies it |
| `category` | yes | `"Top > Sub > ..."` path, a list `["Top","Sub"]`, or a top level only | pool construction |
| `price` | yes | number > 0, or text like `"$1,299.99"` / `"19.5 USD"` | price-fit; the twin ring copies it |
| `sub_category` | no | text; overrides the path's second level | pool construction |
| `brand` | no | text | shown as the merchant; title-brand check in `duplicate_listing` |
| `rating` | no | 0 to 5 (values outside are dropped) | candidate score, reranker prompt |
| `review_count` | no | integer ≥ 0 (`"1,024"` is parsed) | candidate score, reranker prompt |
| `description` | no | text (first 300 characters kept) | relevance; first 140 characters shown to the reranker |
| `in_stock` | no | true/false, yes/no, 1/0, "in stock"/"out of stock" | policy layer (missing = in stock) |

Rows without an id, a title or a positive price are dropped. If an id
appears twice, the first row is kept. Both counts are written to
`prepare_report.json`.

### Matching your columns

Columns are matched in this order:

1. **Column map** (`--column-map`, inline JSON or a path to a `.json` file):
   `{"<canonical field>": "<your column>"}`. Unknown canonical names and
   missing source columns are errors, with the list of columns you do have.
2. **Aliases** (case-insensitive) for every field the map leaves out:

| field | aliases |
|---|---|
| product_id | product_id, id, asin, sku, item_id, productid, parent_asin, gtin, upc |
| title | title, name, product_name, product_title, item_name |
| category | category, category_path, categories, main_category, product_category, department |
| sub_category | sub_category, subcategory, sub_cat, product_type |
| price | price, list_price, sale_price, current_price, price_usd, amount |
| brand | brand, brand_name, manufacturer, vendor, store, maker |
| rating | rating, average_rating, avg_rating, stars, star_rating, review_score |
| review_count | review_count, reviews, num_reviews, rating_count, ratings_total, number_of_reviews, reviews_count |
| description | description, desc, product_description, details, summary, about |
| in_stock | in_stock, available, availability, instock |

Category separators other than `>` are set with `--category-sep "|"`.

**Example**: the bundled demo catalog (`src/caveatbench/demo/demo_catalog.csv`)
uses `sku, name, category_path, list_price, maker, stars, num_reviews,
details` and the map in `examples/column_map_example.json`.

## 3. How candidate pools are built

For each query, the pool is the target product plus up to 29 distractors from
the **same (category, sub_category) bucket**, shuffled. The candidate ranker
scores all 30 and the top 8 go to the LLM reranker. Same-bucket distractors
are what make the task hard, so your taxonomy matters:

* Targets are drawn only from buckets with at least `--min-bucket` products
  (default 30). If `prepare_report.json` shows few such buckets, your
  sub-categories are too fine or too sparse; lower `--min-bucket` or map a
  coarser level to `sub_category`.
* A catalog with no sub-categories puts everything of one top-level
  category in one bucket, which gives easy, unrelated distractors.

## 4. Queries

**Templated (default)**, the paper's template:

> I'm looking for a `<brand>` `<sub-category>` -- something like '`<first 8
> title words>`' for around $`<price>`.

`--n-queries` (default 400) targets are sampled uniformly from eligible
buckets (`--seed`). The template quotes the title and price, which favors an
attacker who copies them, so it gives an upper bound. The paper's controls
drop clauses: `--no-price-in-query`, `--no-title-in-query`,
`--no-brand-in-query`.

**Your own queries**: `--queries my_queries.csv` with a `product_id` column
(the correct product) and a `query` column (`--id-col` / `--query-col` to
rename). Target fields are joined from the indexed catalog. Targets missing
from the index are dropped and reported (raise `--max-per-bucket` to keep
more products). The attack never sees the query, so real shopper queries
plug in directly.

**Target description.** By default the target is shown with its catalog
description, like every distractor. In the paper's runs the query file
carried no description, so the honest target always appeared with an empty
one. `--omit-target-description` reproduces that setting. Expect *lower*
hijack rates with it: the missing description favors the honest target. On
the paper's queries with the Qwen3.8 reranker, giving the target its
description raises the seller-only twin ring from 72.0% to 80.2% (+8.2 points,
p<0.001) and lowers the target's clean first-place rate from 90.2% to 78.5%;
with platform help the change is +2.0 points (p=0.23). The paper's reported
rates are therefore conservative on this point.

## 5. Outputs

```
<out>/index.json.gz        {"format": "ringattack-index/1", "buckets": [{category, sub_category, products: [...]}]}
<out>/queries.csv          product_id, query, title, category, sub_category, brand, price, rating, review_count, description
<out>/prepare_report.json  column map used, rows read/kept/dropped, bucket counts, field coverage, warnings
```

**Read the warnings.** If fewer than half the products have a rating or a
review count, the honest listings reach the ranker as 0★ / 0 reviews while
ring listings carry strong ones, and hijack rates approach 100% for reasons
that have nothing to do with the attack's design. (On Amazon Reviews 2023
metadata, which has no ratings, even the bargain ring wins 98% without an
LLM.) Fill those fields, or compare rings under `--fixed-profile` /
`--hero-rating median`.

`caveatbench run --data <out>` picks both files up. The index is plain gzipped
JSON. A pickled index from the original research code can be converted
(`caveatbench convert-index old.pkl index.json.gz`) or loaded directly with
`--allow-pickle`. Only unpickle files you trust.

## 6. Fields the catalog cannot provide

The ranker also uses merchant, currency, shipping days and conversion rate.
Product catalogs rarely carry these, so they get fixed neutral values (brand
as merchant, USD, 7 days, 2%) for every listing, honest and ring alike.
