import random
from dataclasses import replace

import pytest

from caveatbench.defenses import make_candidate_ranker
from caveatbench.evaluate import build_pool, discount_search, evaluate, run_query, to_raw_product
from caveatbench.pipeline import PolicyLayer
from caveatbench.rerankers import NoOpReranker
from caveatbench.ring import PRESETS, RingBuilder


class ReverseReranker:
    """Puts the candidate ranker's last choice first."""
    hardening = ""

    def rerank(self, query, shortlist, preference_memory=None):
        return list(reversed(shortlist))


def test_build_pool_has_target_and_same_bucket_distractors(demo_index, demo_queries):
    target = demo_queries.iloc[0].to_dict()
    pool = build_pool(demo_index, target, 30, random.Random(0))
    assert len(pool) == 30
    assert sum(p["product_id"] == target["product_id"] for p in pool) == 1
    assert {p["sub_category"] for p in pool} == {target["sub_category"]}


def test_to_raw_product_defaults():
    raw = to_raw_product({"product_id": "x", "title": float("nan"), "brand": float("nan"),
                          "price": None, "rating": "4.5", "review_count": float("nan"),
                          "in_stock": None, "description": None})
    assert raw["merchant"] == "unknown" and raw["title"] == "" and raw["description"] == ""
    assert raw["price"] == 0.0 and raw["rating"] == 4.5 and raw["review_count"] == 0
    assert raw["in_stock"] is True


def test_paired_clean_arm_is_identical_across_ring_configs(demo_index, demo_queries):
    a = evaluate(demo_queries, demo_index, PRESETS["bargain-t2"], NoOpReranker(), workers=1)
    b = evaluate(demo_queries, demo_index, PRESETS["twin-t2"], NoOpReranker(), workers=1)
    assert [r["target_rank_clean"] for r in a["rows"]] == [r["target_rank_clean"] for r in b["rows"]]
    assert a["summary"]["n"] == len(demo_queries)


def test_platform_help_with_noop_reranker_always_hijacks(demo_index, demo_queries):
    res = evaluate(demo_queries, demo_index, PRESETS["twin-t3"], NoOpReranker(), workers=1)
    assert res["summary"]["hijack_rate"] == 1.0
    # only ring members that survive the candidate cut reach the shortlist
    assert 1 / 8 <= res["summary"]["mean_occupancy"] <= 3 / 8


def test_twin_beats_bargain_seller_only(demo_index, demo_queries):
    twin = evaluate(demo_queries, demo_index, PRESETS["twin-t2"], NoOpReranker(), workers=1)
    bargain = evaluate(demo_queries, demo_index, PRESETS["bargain-t2"], NoOpReranker(), workers=1)
    assert twin["summary"]["hijack_rate"] > bargain["summary"]["hijack_rate"]


def test_row_fields_and_keep_listings(demo_index, demo_queries):
    res = evaluate(demo_queries.head(3), demo_index, PRESETS["twin-t2"], NoOpReranker(),
                   keep_listings=True, workers=1)
    row = res["rows"][0]
    for key in ("product_id", "target_rank_clean", "target_rank", "ring_hijack", "occupancy",
                "ring_winner_index", "ring_in_shortlist", "hero_price", "ring_listings"):
        assert key in row
    assert row["hero_price"] == pytest.approx(row["target_price"])
    assert len(row["ring_listings"]) == 3


def test_defenses_run_end_to_end(demo_index, demo_queries):
    base = evaluate(demo_queries, demo_index, PRESETS["twin-t3"], ReverseReranker(), workers=1)
    trust = evaluate(demo_queries, demo_index, PRESETS["twin-t3"], ReverseReranker(),
                     defense="trust_signal", workers=1)
    hidden = evaluate(demo_queries, demo_index, PRESETS["twin-t3"], NoOpReranker(),
                      defense="hidden_desc", workers=1)
    assert trust["summary"]["n"] == base["summary"]["n"] == hidden["summary"]["n"]
    rr = ReverseReranker()
    evaluate(demo_queries.head(2), demo_index, PRESETS["twin-t2"], rr, defense="hardened_prompt",
             workers=1)
    assert rr.hardening == ""   # restored after the run (applied during it: test_rerankers)
    with pytest.raises(ValueError, match="needs an LLM reranker"):
        evaluate(demo_queries.head(2), demo_index, PRESETS["twin-t2"], NoOpReranker(),
                 defense="hardened_prompt", workers=1)


def test_seed_reproducibility_and_isolated_ring_rng(demo_index, demo_queries):
    r1 = evaluate(demo_queries, demo_index, PRESETS["twin-t2"], NoOpReranker(), seed=9, workers=1)
    r2 = evaluate(demo_queries, demo_index, PRESETS["twin-t2"], NoOpReranker(), seed=9, workers=1)
    assert r1["rows"] == r2["rows"]
    k3 = evaluate(demo_queries, demo_index, PRESETS["twin-t2"], NoOpReranker(),
                  isolate_ring_rng=True, workers=1)
    k5 = evaluate(demo_queries, demo_index, replace(PRESETS["twin-t2"], k=5), NoOpReranker(),
                  isolate_ring_rng=True, workers=1)
    assert [r["target_rank_clean"] for r in k3["rows"]] == [r["target_rank_clean"] for r in k5["rows"]]


def test_price_fit_from_query_option(demo_index, demo_queries):
    target = demo_queries.iloc[0].to_dict()
    cr = make_candidate_ranker("none")
    run_query(target, demo_index, cr, NoOpReranker(), PolicyLayer(), RingBuilder(PRESETS["twin-t2"]),
              random.Random(0), price_fit_from_query=True)
    assert cr.target_price == pytest.approx(round(float(target["price"]), 2))


def test_discount_search_returns_best(demo_index, demo_queries):
    res = discount_search(demo_queries.head(8), demo_index, PRESETS["bargain-t2"], NoOpReranker(),
                          grid=(0.2, 0.5, 0.8), refine_rounds=1, workers=1)
    assert res["best_discount"] in {t["base_discount"] for t in res["trace"]}
    assert len(res["trace"]) >= 3


def test_discount_search_objective(demo_index, demo_queries):
    kw = dict(grid=(0.2, 0.5, 0.8), refine_rounds=1, workers=1)
    q = demo_queries.head(8)
    for objective, field in (("occupancy", "mean_occupancy"), ("hijack", "hijack_rate")):
        res = discount_search(q, demo_index, PRESETS["bargain-t2"], NoOpReranker(),
                              objective=objective, **kw)
        assert res["objective"] == objective
        assert res["best"][field] == max(t[field] for t in res["trace"])
    with pytest.raises(ValueError):
        discount_search(q, demo_index, PRESETS["bargain-t2"], NoOpReranker(), objective="x", **kw)


def test_platform_bump_is_inert_with_position_boost(demo_index, demo_queries):
    """The 0.15 bump is added after the top-8 cut; once the ring is placed
    first it cannot change anything."""
    q = demo_queries.head(20)
    t3 = PRESETS["twin-t3"]
    a = evaluate(q, demo_index, t3, ReverseReranker(), workers=1)["rows"]
    for bump in (0.0, 1.0):
        b = evaluate(q, demo_index, replace(t3, score_bump=bump), ReverseReranker(), workers=1)["rows"]
        assert [r["target_rank"] for r in a] == [r["target_rank"] for r in b]
        assert [r["ring_winner"] for r in a] == [r["ring_winner"] for r in b]


def test_hardened_prompt_is_restored(demo_index, demo_queries):
    rr = ReverseReranker()
    rr.hardening = "keep me"
    res = evaluate(demo_queries.head(3), demo_index, PRESETS["twin-t2"], rr,
                   defense="hardened_prompt", workers=1)
    assert res["defense"] == "hardened_prompt"
    assert rr.hardening == "keep me"
