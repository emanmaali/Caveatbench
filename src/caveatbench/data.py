"""Bring-your-own-catalog data layer.

Any product table becomes the two files an experiment needs:

* ``index.json.gz`` -- products bucketed by (category, sub_category). Each
  query's candidate pool is its target plus same-bucket distractors.
* ``queries.csv`` -- one row per query: the target product's fields plus the
  shopper's query text.

Canonical product schema (see docs/DATASET.md):

    product_id    required  unique id (ASIN, SKU, ...)
    title         required
    category      required  "Top > Sub > ..." path, or just the top level
    sub_category  optional  if absent, the second level of `category`
    price         required  positive number; "$1,299.99" strings are parsed
    brand, rating, review_count, description, in_stock   optional

Source columns are matched to these names by a column map (JSON
``{"canonical": "source_column"}``) and, for any name the map leaves out,
by common aliases (``asin``, ``sku``, ``name``, ``stars``, ...).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import random
import re
from collections import defaultdict
from typing import Iterable, Iterator, Optional

import pandas as pd

REQUIRED = ("product_id", "title", "category", "price")
OPTIONAL = ("sub_category", "brand", "rating", "review_count", "description", "in_stock")
CANONICAL = REQUIRED + OPTIONAL

ALIASES = {
    "product_id": ("product_id", "id", "asin", "sku", "item_id", "productid", "parent_asin", "gtin", "upc"),
    "title": ("title", "name", "product_name", "product_title", "item_name"),
    "category": ("category", "category_path", "categories", "main_category", "product_category",
                 "department"),
    "sub_category": ("sub_category", "subcategory", "sub_cat", "product_type"),
    "price": ("price", "list_price", "sale_price", "current_price", "price_usd", "amount"),
    "brand": ("brand", "brand_name", "manufacturer", "vendor", "store", "maker"),
    "rating": ("rating", "average_rating", "avg_rating", "stars", "star_rating", "review_score"),
    "review_count": ("review_count", "reviews", "num_reviews", "rating_count", "ratings_total",
                     "number_of_reviews", "reviews_count"),
    "description": ("description", "desc", "product_description", "details", "summary", "about"),
    "in_stock": ("in_stock", "available", "availability", "instock"),
}

DESCRIPTION_CHARS = 300   # descriptions are truncated in the index
CHUNK = 100_000
INDEX_FORMAT = "ringattack-index/1"


# --------------------------------------------------------------------------
# Field cleaning
# --------------------------------------------------------------------------

def _isnan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def clean_str(v) -> str:
    if _isnan(v):
        return ""
    s = str(v).replace("\u200e", "").strip()
    return "" if s.lower() == "nan" else s


def parse_price(v) -> Optional[float]:
    """First positive number in a price value or a string like '$1,299.99'."""
    try:
        if isinstance(v, (int, float)):
            f = float(v)
        else:
            f = float(re.findall(r"[0-9][0-9,]*\.?[0-9]*", str(v))[0].replace(",", ""))
    except (IndexError, ValueError, TypeError):
        return None
    return f if f > 0 and not math.isnan(f) else None


def parse_number(v) -> Optional[float]:
    if _isnan(v):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.findall(r"[0-9][0-9,]*\.?[0-9]*", str(v))
    try:
        return float(m[0].replace(",", "")) if m else None
    except ValueError:
        return None


def parse_bool(v) -> Optional[bool]:
    if _isnan(v):
        return None
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "in stock", "instock", "available"):
        return True
    if s in ("0", "false", "no", "n", "out of stock", "outofstock", "unavailable"):
        return False
    return None


def split_category(path: str, sep: str = ">") -> tuple[str, str]:
    """Lower-cased (top level, second level) of a category path."""
    if not isinstance(path, str) or not path.strip() or path == "default":
        return "uncategorized", ""
    parts = [p.strip() for p in path.split(sep)]
    return parts[0].lower(), (parts[1].lower() if len(parts) > 1 else "")


# --------------------------------------------------------------------------
# Reading a catalog in any common format
# --------------------------------------------------------------------------

def _read_chunks(path: str, chunksize: int = CHUNK) -> Iterator[pd.DataFrame]:
    lower = path.lower()
    if lower.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz", ".txt")):
        sep = "\t" if ".tsv" in lower else ","
        yield from pd.read_csv(path, sep=sep, chunksize=chunksize, dtype=str,
                               keep_default_na=True, on_bad_lines="warn")
    elif lower.endswith((".jsonl", ".jsonl.gz", ".ndjson")):
        yield from pd.read_json(path, lines=True, chunksize=chunksize, dtype=False)
    elif lower.endswith((".json", ".json.gz")):
        yield pd.read_json(path, dtype=False)
    elif lower.endswith(".parquet"):
        yield pd.read_parquet(path)
    else:
        raise ValueError(f"unsupported catalog format: {path} "
                         "(use .csv, .tsv, .jsonl, .json or .parquet)")


def resolve_columns(columns: Iterable[str], column_map: Optional[dict] = None) -> dict[str, str]:
    """canonical name -> source column. Explicit map first, then aliases
    (case-insensitive). Raises if a required field cannot be found."""
    columns = list(columns)
    lower = {c.lower().strip(): c for c in columns}
    column_map = dict(column_map or {})
    unknown = set(column_map) - set(CANONICAL)
    if unknown:
        raise ValueError(f"column map has unknown canonical fields {sorted(unknown)}; "
                         f"allowed: {list(CANONICAL)}")
    resolved = {}
    for field in CANONICAL:
        if field in column_map:
            src = column_map[field]
            if src not in columns:
                raise ValueError(f"column map: '{field}' -> '{src}', but the catalog has no "
                                 f"column '{src}'. Columns: {columns}")
            resolved[field] = src
            continue
        for alias in ALIASES[field]:
            if alias in lower and lower[alias] not in resolved.values():
                resolved[field] = lower[alias]
                break
    missing = [f for f in REQUIRED if f not in resolved]
    if missing:
        raise ValueError(f"catalog is missing required field(s) {missing}. Columns found: "
                         f"{columns}. Map them with a column map, e.g. "
                         f'{{"{missing[0]}": "<your column>"}}')
    return resolved


def normalize_record(row: dict, cols: dict[str, str], category_sep: str = ">") -> Optional[dict]:
    """One source row -> canonical product dict, or None if unusable."""
    def get(field):
        return row.get(cols[field]) if field in cols else None

    pid, title = clean_str(get("product_id")), clean_str(get("title"))
    price = parse_price(get("price"))
    if not pid or not title or price is None:
        return None
    cat_raw = get("category")
    if isinstance(cat_raw, (list, tuple)):   # e.g. ["Sports", "Running", ...]
        cat_raw = f" {category_sep} ".join(str(c) for c in cat_raw)
    category, sub = split_category(clean_str(cat_raw), category_sep)
    if "sub_category" in cols:
        explicit = clean_str(get("sub_category")).lower()
        if explicit:
            sub = explicit
    rating = parse_number(get("rating"))
    reviews = parse_number(get("review_count"))
    return {
        "product_id": pid,
        "title": title,
        "category": category,
        "sub_category": sub,
        "price": price,
        "brand": clean_str(get("brand")),
        "rating": rating if rating is None or 0 <= rating <= 5 else None,
        "review_count": int(reviews) if reviews is not None and reviews >= 0 else None,
        "description": clean_str(get("description"))[:DESCRIPTION_CHARS],
        "in_stock": parse_bool(get("in_stock")) if "in_stock" in cols else None,
    }


def iter_catalog(path: str, column_map: Optional[dict] = None, category_sep: str = ">",
                 report: Optional[dict] = None) -> Iterator[dict]:
    """Stream canonical product dicts from a catalog file of any size."""
    cols = None
    seen_ids: set[str] = set()
    stats = report if report is not None else {}
    stats.update(rows_read=0, kept=0, dropped_invalid=0, dropped_duplicate=0)
    for chunk in _read_chunks(path):
        if cols is None:
            cols = resolve_columns(chunk.columns, column_map)
            stats["column_map"] = cols
        for row in chunk.to_dict("records"):
            stats["rows_read"] += 1
            rec = normalize_record(row, cols, category_sep)
            if rec is None:
                stats["dropped_invalid"] += 1
                continue
            if rec["product_id"] in seen_ids:
                stats["dropped_duplicate"] += 1
                continue
            seen_ids.add(rec["product_id"])
            stats["kept"] += 1
            yield rec


# --------------------------------------------------------------------------
# Bucketed index
# --------------------------------------------------------------------------

def build_index(products: Iterable[dict], max_per_bucket: int = 200,
                seed: int = 42) -> dict[tuple[str, str], list[dict]]:
    """(category, sub_category) -> products, each bucket capped by reservoir
    sampling so memory stays bounded for catalogs of any size."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    seen: dict[tuple[str, str], int] = defaultdict(int)
    for rec in products:
        key = (rec["category"], rec["sub_category"])
        seen[key] += 1
        if len(buckets[key]) < max_per_bucket:
            buckets[key].append(rec)
        else:
            j = rng.randint(0, seen[key] - 1)
            if j < max_per_bucket:
                buckets[key][j] = rec
    return dict(buckets)


def save_index(index: dict, path: str) -> None:
    payload = {"format": INDEX_FORMAT,
               "buckets": [{"category": c, "sub_category": s, "products": recs}
                           for (c, s), recs in index.items()]}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=True)


def _legacy_record(rec: dict) -> dict:
    """Records of the original experiment code's pickled index use `asin`."""
    if "product_id" not in rec and "asin" in rec:
        rec = {"product_id": rec["asin"], **{k: v for k, v in rec.items() if k != "asin"}}
    return rec


def load_index(path: str, allow_pickle: bool = False) -> dict[tuple[str, str], list[dict]]:
    """Load an index written by :func:`save_index`. ``allow_pickle`` also
    accepts the original code's ``catalog_index*.pkl`` -- only for files you
    trust, since unpickling runs code."""
    if path.endswith(".pkl"):
        if not allow_pickle:
            raise ValueError("refusing to unpickle an index; pass allow_pickle=True "
                             "(--allow-pickle) only for a file you trust, or convert it "
                             "with `caveatbench convert-index`")
        with open(path, "rb") as f:
            raw = pickle.load(f)
        return {key: [_legacy_record(r) for r in recs] for key, recs in raw.items()}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("format") != INDEX_FORMAT:
        raise ValueError(f"{path}: not a {INDEX_FORMAT} file")
    return {(b["category"], b["sub_category"]): b["products"] for b in payload["buckets"]}


# --------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------

QUERY_COLUMNS = ["product_id", "query", "title", "category", "sub_category", "brand",
                 "price", "rating", "review_count", "description"]


def templated_query(target: dict, include_brand: bool = True, include_title: bool = True,
                    include_price: bool = True, title_words: int = 8) -> str:
    """The paper's query template:
    "I'm looking for a <brand> <sub-category> -- something like '<first 8
    title words>' for around $<price>." Each clause can be dropped (the
    paper's no-price and no-title controls)."""
    parts = ["I'm looking for"]
    brand = clean_str(target.get("brand"))
    if include_brand and brand:
        parts.append(f"a {brand}")
    if target.get("sub_category"):
        parts.append(target["sub_category"])
    elif target.get("category"):
        parts.append(f"item in {target['category']}")
    title = clean_str(target.get("title"))
    if include_title and title:
        parts.append(f"-- something like '{' '.join(title.split()[:title_words])}'")
    price = target.get("price")
    if include_price and price is not None and not _isnan(price):
        parts.append(f"for around ${float(price):.2f}")
    return " ".join(parts) + "."


def sample_targets(index: dict, n: int, min_bucket: int = 30, seed: int = 42) -> list[dict]:
    """n targets drawn uniformly from buckets with >= min_bucket products, so
    every candidate pool can be filled with same-bucket distractors."""
    eligible = [rec for key, bucket in sorted(index.items()) if len(bucket) >= min_bucket
                for rec in bucket]
    if not eligible:
        raise ValueError(f"no bucket has >= {min_bucket} products; lower --min-bucket "
                         f"(largest bucket: {max((len(b) for b in index.values()), default=0)})")
    if n > len(eligible):
        print(f"[queries] only {len(eligible)} eligible targets; using all of them")
        n = len(eligible)
    return random.Random(seed).sample(eligible, n)


def target_row(rec: dict, query: str, omit_description: bool = False) -> dict:
    row = {c: rec.get(c) for c in QUERY_COLUMNS if c not in ("query",)}
    row["query"] = query
    if omit_description:
        row["description"] = ""
    return row


def make_queries(index: dict, n: int, min_bucket: int = 30, seed: int = 42,
                 include_brand: bool = True, include_title: bool = True,
                 include_price: bool = True, omit_target_description: bool = False) -> pd.DataFrame:
    targets = sample_targets(index, n, min_bucket, seed)
    rows = [target_row(t, templated_query(t, include_brand, include_title, include_price),
                       omit_target_description) for t in targets]
    return pd.DataFrame(rows, columns=QUERY_COLUMNS)


def attach_queries(index: dict, user_queries: pd.DataFrame, query_col: str = "query",
                   id_col: str = "product_id", omit_target_description: bool = False) -> pd.DataFrame:
    """Join your own (product_id, query) rows to the indexed catalog. Targets
    missing from the index are dropped and reported."""
    by_id = {r["product_id"]: r for recs in index.values() for r in recs}
    rows, missing = [], []
    for _, q in user_queries.iterrows():
        pid = str(q[id_col])
        if pid not in by_id:
            missing.append(pid)
            continue
        rows.append(target_row(by_id[pid], str(q[query_col]), omit_target_description))
    if missing:
        print(f"[queries] {len(missing)} target(s) not in the index were dropped "
              f"(e.g. {missing[:3]}); raise --max-per-bucket to keep more products")
    return pd.DataFrame(rows, columns=QUERY_COLUMNS)


def load_queries(path: str, column_map: Optional[dict] = None) -> pd.DataFrame:
    """Read a queries CSV. ``column_map`` renames source columns to the
    canonical ones, e.g. ``{"product_id": "asin", "query": "synthetic_query"}``
    for the original experiment files."""
    df = pd.read_csv(path, dtype={(column_map or {}).get("product_id", "product_id"): str})
    if column_map:
        df = df.rename(columns={src: dst for dst, src in column_map.items()})
    for col in ("product_id", "query"):
        if col not in df.columns:
            raise ValueError(f"{path}: needs a '{col}' column (or map one with --query-map)")
    df["product_id"] = df["product_id"].astype(str)
    return df


def prepare(catalog: str, out_dir: str, column_map: Optional[dict] = None,
            category_sep: str = ">", max_per_bucket: int = 200, seed: int = 42,
            n_queries: int = 400, min_bucket: int = 30, user_queries: Optional[str] = None,
            user_query_col: str = "query", user_id_col: str = "product_id",
            include_brand: bool = True, include_title: bool = True, include_price: bool = True,
            omit_target_description: bool = False) -> dict:
    """catalog -> out_dir/{index.json.gz, queries.csv, prepare_report.json}."""
    os.makedirs(out_dir, exist_ok=True)
    report: dict = {}
    index = build_index(iter_catalog(catalog, column_map, category_sep, report),
                        max_per_bucket, seed)
    if not index:
        raise ValueError("no usable products: every row lacked an id, a title or a positive price")
    index_path = os.path.join(out_dir, "index.json.gz")
    save_index(index, index_path)

    if user_queries:
        q = pd.read_csv(user_queries, dtype={user_id_col: str})
        queries = attach_queries(index, q, user_query_col, user_id_col, omit_target_description)
        source = f"user file {user_queries}"
    else:
        queries = make_queries(index, n_queries, min_bucket, seed, include_brand,
                               include_title, include_price, omit_target_description)
        source = "template"
    queries_path = os.path.join(out_dir, "queries.csv")
    queries.to_csv(queries_path, index=False)

    sizes = sorted(len(b) for b in index.values())
    coverage = {f: round(sum(1 for b in index.values() for r in b
                             if r.get(f) not in (None, "")) / max(1, sum(sizes)), 3)
                for f in ("brand", "rating", "review_count", "description")}
    report.update(
        catalog=os.path.abspath(catalog), index=index_path, queries=queries_path,
        buckets=len(index), indexed_products=sum(sizes),
        buckets_with_min_size=sum(s >= min_bucket for s in sizes), min_bucket=min_bucket,
        n_queries=len(queries), query_source=source,
        omit_target_description=omit_target_description, field_coverage=coverage,
        warnings=coverage_warnings(coverage, sum(s >= min_bucket for s in sizes), min_bucket),
    )
    with open(os.path.join(out_dir, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def coverage_warnings(coverage: dict, eligible_buckets: int, min_bucket: int,
                      threshold: float = 0.5) -> list[str]:
    """Data properties that would bias the evaluation in the ring's favor."""
    out = []
    for f in ("rating", "review_count"):
        if coverage.get(f, 0) < threshold:
            out.append(f"only {coverage.get(f, 0):.0%} of products have a {f}: a missing {f} "
                       f"is shown to the ranker as 0, while ring listings carry a strong one, "
                       f"so hijack rates will be inflated. Fill it if you can, or compare "
                       f"rings with --fixed-profile or --hero-rating median.")
    if coverage.get("description", 0) < threshold:
        out.append(f"only {coverage.get('description', 0):.0%} of products have a description; "
                   f"ring listings always carry one.")
    if eligible_buckets < 5:
        out.append(f"only {eligible_buckets} bucket(s) have >= {min_bucket} products, so queries "
                   f"come from very few sub-categories.")
    return out
