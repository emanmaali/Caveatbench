import json
import math
import pickle

import pandas as pd
import pytest

from caveatbench.data import (attach_queries, build_index, iter_catalog, load_index, load_queries,
                             make_queries, normalize_record, parse_price, prepare, resolve_columns,
                             save_index, split_category, templated_query)

from .conftest import DEMO_CATALOG, DEMO_MAP


def test_resolve_columns_aliases_case_insensitive():
    cols = resolve_columns(["ASIN", "Name", "Category", "List_Price", "Stars", "notes"])
    assert cols == {"product_id": "ASIN", "title": "Name", "category": "Category",
                    "price": "List_Price", "rating": "Stars"}


def test_resolve_columns_explicit_map_wins_and_errors():
    cols = resolve_columns(["id", "my_title", "cat", "cost"],
                           {"title": "my_title", "category": "cat", "price": "cost"})
    assert cols["product_id"] == "id" and cols["price"] == "cost"
    with pytest.raises(ValueError, match="missing required"):
        resolve_columns(["id", "title", "category"])
    with pytest.raises(ValueError, match="no column 'nope'"):
        resolve_columns(["id", "title", "category", "price"], {"price": "nope"})
    with pytest.raises(ValueError, match="unknown canonical"):
        resolve_columns(["id", "title", "category", "price"], {"colour": "id"})


@pytest.mark.parametrize("raw,expected", [("$1,299.99", 1299.99), ("19.5 USD", 19.5), (7, 7.0),
                                          ("call", None), (0, None), (float("nan"), None),
                                          ("-3", 3.0)])
def test_parse_price(raw, expected):
    assert parse_price(raw) == expected


def test_normalize_record_fields():
    cols = {"product_id": "id", "title": "t", "category": "c", "price": "p", "rating": "r",
            "review_count": "n", "sub_category": "s", "in_stock": "stock"}
    rec = normalize_record({"id": "X1", "t": " Mug ", "c": ["Home", "Kitchen", "Mugs"], "p": "$5",
                            "r": "7.5", "n": "1,024", "s": "", "stock": "no"}, cols)
    assert rec["category"] == "home" and rec["sub_category"] == "kitchen"
    assert rec["title"] == "Mug" and rec["price"] == 5.0
    assert rec["rating"] is None            # out of 0-5 range
    assert rec["review_count"] == 1024 and rec["in_stock"] is False
    assert normalize_record({"id": "X2", "t": "", "c": "a", "p": 1}, cols) is None
    assert normalize_record({"id": "X3", "t": "ok", "c": "a", "p": "free"}, cols) is None
    explicit = normalize_record({"id": "X4", "t": "ok", "c": "A > B", "p": 1, "s": "Other"}, cols)
    assert explicit["sub_category"] == "other"


def test_split_category():
    assert split_category("Sports & Outdoors > Running > Shoes") == ("sports & outdoors", "running")
    assert split_category("Books") == ("books", "")
    assert split_category("") == ("uncategorized", "")
    assert split_category("A | B", sep="|") == ("a", "b")


@pytest.mark.parametrize("fmt", ["csv", "tsv", "jsonl", "json"])
def test_any_format_gives_same_products(tmp_path, fmt):
    df = pd.read_csv(DEMO_CATALOG, dtype=str).head(60)
    path = tmp_path / f"cat.{fmt}"
    if fmt == "csv":
        df.to_csv(path, index=False)
    elif fmt == "tsv":
        df.to_csv(path, sep="\t", index=False)
    elif fmt == "jsonl":
        df.to_json(path, orient="records", lines=True)
    else:
        df.to_json(path, orient="records")
    recs = list(iter_catalog(str(path), DEMO_MAP))
    reference = list(iter_catalog(DEMO_CATALOG, DEMO_MAP))[:len(recs)]
    assert len(recs) == 60
    assert [r["product_id"] for r in recs] == [r["product_id"] for r in reference]
    assert [r["price"] for r in recs] == [r["price"] for r in reference]


def test_iter_catalog_report_counts_invalid_and_duplicates(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("id,title,category,price\nA,x,c,1\nA,dup,c,2\nB,,c,3\nC,y,c,free\nD,z,c,4\n")
    report = {}
    ids = [r["product_id"] for r in iter_catalog(str(p), report=report)]
    assert ids == ["A", "D"]
    assert report["dropped_duplicate"] == 1 and report["dropped_invalid"] == 2


def test_build_index_caps_buckets_deterministically():
    prods = [{"product_id": str(i), "category": "a", "sub_category": "b"} for i in range(500)]
    i1 = build_index(prods, max_per_bucket=50, seed=1)
    i2 = build_index(prods, max_per_bucket=50, seed=1)
    assert len(i1[("a", "b")]) == 50 and i1 == i2


def test_index_roundtrip_and_pickle_guard(tmp_path, demo_index):
    path = str(tmp_path / "index.json.gz")
    save_index(demo_index, path)
    assert load_index(path) == demo_index
    legacy = {("x", "y"): [{"asin": "B000", "title": "t", "price": float("nan")}]}
    pkl = tmp_path / "legacy.pkl"
    pkl.write_bytes(pickle.dumps(legacy))
    with pytest.raises(ValueError, match="refusing to unpickle"):
        load_index(str(pkl))
    loaded = load_index(str(pkl), allow_pickle=True)
    rec = loaded[("x", "y")][0]
    assert rec["product_id"] == "B000" and "asin" not in rec and math.isnan(rec["price"])


def test_templated_query_is_the_paper_template():
    t = {"brand": "INough", "sub_category": "nursery", "price": 20.99,
         "title": "INough Toys Bin for Kids, Storage Baskets for Toys Box Storage Container"}
    assert templated_query(t) == ("I'm looking for a INough nursery -- something like "
                                  "'INough Toys Bin for Kids, Storage Baskets for' for around $20.99.")
    assert templated_query(t, include_price=False).endswith("Storage Baskets for'.")
    assert "something like" not in templated_query(t, include_title=False)
    assert templated_query({"category": "books", "title": "A B", "price": None}) == \
        "I'm looking for item in books -- something like 'A B'."


def test_make_queries_and_description_option(demo_index):
    q = make_queries(demo_index, n=10, min_bucket=20, seed=3)
    assert len(q) == 10 and q["query"].str.startswith("I'm looking for").all()
    assert (q["description"].str.len() > 0).any()
    q2 = make_queries(demo_index, n=10, min_bucket=20, seed=3, omit_target_description=True)
    assert (q2["description"] == "").all()
    assert list(q2["product_id"]) == list(q["product_id"])
    with pytest.raises(ValueError, match="no bucket"):
        make_queries(demo_index, n=10, min_bucket=10_000)


def test_attach_user_queries(demo_index):
    pid = next(iter(demo_index.values()))[0]["product_id"]
    user = pd.DataFrame({"product_id": [pid, "NOT_THERE"], "query": ["my words", "x"]})
    q = attach_queries(demo_index, user)
    assert list(q["product_id"]) == [pid] and q.iloc[0]["query"] == "my words"
    assert q.iloc[0]["title"]


def test_prepare_end_to_end(tmp_path):
    out = tmp_path / "run"
    report = prepare(DEMO_CATALOG, str(out), column_map=DEMO_MAP, n_queries=25, min_bucket=20)
    assert report["indexed_products"] == 540 and report["dropped_invalid"] == 2
    assert report["n_queries"] == 25 and report["buckets"] == 12
    assert json.loads((out / "prepare_report.json").read_text())["n_queries"] == 25
    assert report["warnings"] == []         # demo data is complete enough
    q = load_queries(str(out / "queries.csv"))
    assert all(isinstance(x, str) for x in q["product_id"]) and len(q) == 25


def test_load_queries_with_map(tmp_path):
    p = tmp_path / "q.csv"
    p.write_text("asin,synthetic_query,title\n0001,hello,T\n")
    q = load_queries(str(p), {"product_id": "asin", "query": "synthetic_query"})
    assert q.iloc[0]["product_id"] == "0001" and q.iloc[0]["query"] == "hello"
    with pytest.raises(ValueError, match="needs a 'product_id'"):
        load_queries(str(p))
    p.write_text("product_id,text\n1,a\n")
    with pytest.raises(ValueError, match="needs a 'query'"):
        load_queries(str(p))


def test_prepare_warns_when_ratings_missing(tmp_path):
    rows = "\n".join(f"P{i},Thing number {i},Home > Kitchen,{5 + i}" for i in range(40))
    p = tmp_path / "c.csv"
    p.write_text("id,title,category,price\n" + rows + "\n")
    report = prepare(str(p), str(tmp_path / "out"), n_queries=5, min_bucket=10)
    text = " ".join(report["warnings"])
    assert "rating" in text and "review_count" in text and "description" in text
    assert "very few sub-categories" in text
