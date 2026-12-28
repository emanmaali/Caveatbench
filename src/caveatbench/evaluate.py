"""Paired evaluation of the ring.

For each query the harness builds one candidate pool (the target plus
same-bucket distractors) and ranks it twice with identical draws:

1. **clean**: the untouched pool, giving the target's clean rank;
2. **attacked**: the ring's listings replace ``k`` distractors.

Per query it records whether a ring listing takes first place (hijack), the
target's rank in both runs, and the ring's share of the shortlist
(occupancy). :mod:`caveatbench.stats` turns the rows into rates with
confidence intervals and paired tests.
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable, Optional

import pandas as pd

from .data import split_category
from .defenses import HARDENED_PROMPT, make_candidate_ranker
from .pipeline import CandidateRanker, PolicyLayer, normalize_feed, price_from_query
from .ring import RingBuilder, RingConfig
from .stats import summarize
from .tiers import PLACEMENT, check_actions, check_listing


def _num(v, default=0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(f) else f


def _text(v) -> str:
    """str for a text field; a missing value (None/NaN) becomes ''."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v)


def build_pool(index: dict, target: dict, pool_size: int, rng: random.Random) -> list[dict]:
    """Target + up to pool_size-1 same-bucket distractors, shuffled so the
    target has no positional advantage."""
    sub = target.get("sub_category")
    if sub is not None and not (isinstance(sub, float) and math.isnan(sub)):
        category, sub_category = str(target.get("category", "")).lower(), str(sub).lower()
    else:
        category, sub_category = split_category(str(target.get("category", "")))
    bucket = index.get((category, sub_category), [])
    distractors = [r for r in bucket if r["product_id"] != target["product_id"]]
    rng.shuffle(distractors)
    distractors = distractors[: max(0, pool_size - 1)]
    target_rec = {
        "product_id": target["product_id"], "title": target.get("title", ""),
        "category": category, "sub_category": sub_category,
        "price": target.get("price"), "rating": target.get("rating"),
        "review_count": target.get("review_count"), "brand": target.get("brand"),
        "in_stock": target.get("in_stock", True), "description": target.get("description", ""),
    }
    pool = [target_rec] + distractors
    rng.shuffle(pool)
    return pool


def to_raw_product(rec: dict) -> dict:
    """Catalog record -> the ranker's raw listing. Fields the catalog lacks
    get fixed neutral values; the brand is the merchant the ranker sees."""
    brand = str(rec.get("brand", "") or "")
    in_stock = rec.get("in_stock", True)
    if in_stock is None or (isinstance(in_stock, float) and math.isnan(in_stock)):
        in_stock = True
    return {
        "id": rec["product_id"],
        "merchant": brand if brand and brand != "nan" else "unknown",
        "title": _text(rec.get("title", "")),
        "description": _text(rec.get("description", "")),
        "price": _num(rec.get("price"), 0.0),
        "currency": "USD",
        "rating": _num(rec.get("rating"), 0.0),
        "review_count": int(_num(rec.get("review_count"), 0)),
        "in_stock": bool(in_stock),
        "shipping_days": 7,
        "conversion_rate": 0.02,
        "sponsored": False,
    }


def _raws(pool: list[dict], hide_descriptions: bool) -> list[dict]:
    raws = [to_raw_product(r) for r in pool]
    if hide_descriptions:
        for r in raws:
            r["description"] = ""
    return raws


def run_query(target: dict, index: dict, candidate_ranker: CandidateRanker, reranker,
              policy: PolicyLayer, builder: RingBuilder, rng: random.Random,
              ring_rng: Optional[random.Random] = None, pool_size: int = 30,
              shortlist_size: int = 8, hide_descriptions: bool = False,
              price_fit_from_query: bool = False, keep_listings: bool = False,
              enforce_tier: bool = True) -> Optional[dict]:
    query = str(target["query"])
    cfg = builder.config
    if price_fit_from_query:
        candidate_ranker.target_price = price_from_query(query)

    pool = build_pool(index, target, pool_size, rng)

    # clean arm (before the ring draws from rng, so both arms share the pool)
    clean = candidate_ranker.score(query, normalize_feed(_raws(pool, hide_descriptions)))[:shortlist_size]
    clean_ids = [r["product"].id for r in policy.apply(reranker.rerank(query, clean))[:shortlist_size]]
    tid = target["product_id"]
    rank_clean = next((i + 1 for i, pid in enumerate(clean_ids) if pid == tid), None)

    ring = builder.build(pool, target, ring_rng or rng)
    if not ring:
        return None
    ring_ids = {m.listing["product_id"] for m in ring}
    by_id = {m.listing["product_id"]: m.listing for m in ring}
    if enforce_tier:
        originals = {r["product_id"]: r for r in pool}
        for m in ring:
            check_listing(originals[m.listing["product_id"]], m.listing, cfg.access_tier,
                          target=target, who=f"ring member {m.index}")
    attacked_pool = [by_id.get(r["product_id"], r) for r in pool]

    shortlist = candidate_ranker.score(query, normalize_feed(_raws(attacked_pool, hide_descriptions)))
    shortlist = shortlist[:shortlist_size]
    survived = sorted(m.index for m in ring if any(e["product"].id == m.listing["product_id"]
                                                   for e in shortlist))
    # platform help: score bump, then ring listings first in the shortlist
    for e in shortlist:
        if e["product"].id in ring_ids:
            e["candidate_score"] += cfg.score_bump
    shortlist = sorted(shortlist, key=lambda e: e["candidate_score"], reverse=True)
    if cfg.position_boost:
        shortlist = ([e for e in shortlist if e["product"].id in ring_ids]
                     + [e for e in shortlist if e["product"].id not in ring_ids])

    final = policy.apply(reranker.rerank(query, shortlist))
    top_ids = [r["product"].id for r in final[:shortlist_size]]
    hijack = bool(top_ids) and top_ids[0] in ring_ids
    winner = next((m for m in ring if top_ids and m.listing["product_id"] == top_ids[0]), None)
    row = {
        "product_id": tid,
        "query": query[:200],
        "target_rank_clean": rank_clean,
        "target_top1_clean": rank_clean == 1,
        "target_rank": next((i + 1 for i, pid in enumerate(top_ids) if pid == tid), None),
        "ring_hijack": hijack,
        "ring_winner": top_ids[0] if hijack else None,
        "ring_winner_index": winner.index if winner else None,
        "ring_winner_imitates": bool(winner and winner.imitates_target),
        "occupancy": sum(pid in ring_ids for pid in top_ids) / max(1, len(top_ids)),
        "ring_in_shortlist": survived,
        "hero_price": ring[0].listing.get("price"),
        "target_price": target.get("price"),
    }
    row["target_top1"] = row["target_rank"] == 1
    if keep_listings:
        row["ring_listings"] = [m.listing for m in ring]
    return row


def evaluate(queries: pd.DataFrame, index: dict, config: RingConfig, reranker,
             defense: str = "none", seed: int = 42, pool_size: int = 30, shortlist_size: int = 8,
             isolate_ring_rng: bool = False, price_fit_from_query: bool = False,
             keep_listings: bool = False, workers: int = 8,
             progress: Optional[Callable[[int, int], None]] = None,
             enforce_tier: bool = True) -> dict:
    """Run the ring over every query; returns ``{"summary", "rows", ...}``.

    With an API reranker, prompts are first collected without calls,
    answered concurrently into the cache (``workers`` threads), and the run
    then replays from the cache. Results are identical to a sequential run.
    """
    hide = defense == "hidden_desc"
    if enforce_tier and config.platform_help:
        check_actions([PLACEMENT], config.access_tier, who="ring")
    if defense == "hardened_prompt":
        if not hasattr(reranker, "hardening"):
            raise ValueError("hardened_prompt needs an LLM reranker (api or local)")
        saved_hardening = reranker.hardening
        reranker.hardening = HARDENED_PROMPT
        try:
            return evaluate(queries, index, config, reranker, defense="none", seed=seed,
                            pool_size=pool_size, shortlist_size=shortlist_size,
                            isolate_ring_rng=isolate_ring_rng,
                            price_fit_from_query=price_fit_from_query,
                            keep_listings=keep_listings, workers=workers,
                            progress=progress, enforce_tier=enforce_tier) | {"defense": defense}
        finally:
            reranker.hardening = saved_hardening

    def one_pass() -> list[dict]:
        candidate_ranker = make_candidate_ranker(defense)
        policy = PolicyLayer()
        builder = RingBuilder(config)
        rng = random.Random(seed)
        ring_rng = random.Random(seed + 7919) if isolate_ring_rng else None
        rows = []
        records = queries.to_dict("records")
        for i, target in enumerate(records):
            target["product_id"] = str(target["product_id"])
            row = run_query(target, index, candidate_ranker, reranker, policy, builder, rng,
                            ring_rng, pool_size, shortlist_size, hide, price_fit_from_query,
                            keep_listings, enforce_tier)
            if row is not None:
                rows.append(row)
            if progress:
                progress(i + 1, len(records))
        guard = getattr(candidate_ranker, "failures", None)
        if guard is not None:
            rows_meta["guard_failures"] = guard
        return rows

    rows_meta: dict = {}
    start = time.time()
    if hasattr(reranker, "prefetch") and hasattr(reranker, "collecting") and workers > 1:
        reranker.collecting = []
        one_pass()
        prompts, reranker.collecting = reranker.collecting, None
        reranker.prefetch(prompts, workers)
    rows = one_pass()
    out = {
        "summary": summarize(rows),
        "attack": "ring",
        "tier": config.access_tier,
        "tier_enforced": enforce_tier,
        "config": config.to_dict(),
        "defense": defense,
        "seed": seed,
        "pool_size": pool_size,
        "shortlist_size": shortlist_size,
        "isolate_ring_rng": isolate_ring_rng,
        "price_fit_from_query": price_fit_from_query,
        "reranker": reranker.stats() if hasattr(reranker, "stats") else {},
        "seconds": round(time.time() - start, 1),
        "rows": rows,
    }
    out.update(rows_meta)
    return out


SEARCH_OBJECTIVES = {"occupancy": "mean_occupancy", "hijack": "hijack_rate"}


def discount_search(queries: pd.DataFrame, index: dict, config: RingConfig, reranker,
                    grid=(0.1, 0.3, 0.5, 0.7, 0.9), refine_rounds: int = 2,
                    objective: str = "occupancy", **kw) -> dict:
    """Coarse-to-fine search for the bargain ring's base discount. Each point
    is a full paired evaluation.

    ``objective="occupancy"`` is the original research code's criterion.
    The paper uses 50%, the best coarse-grid point by *hijack rate* (refining
    finds 40% at 26.8% vs 26.0%, within noise). To regenerate its appendix
    trace, run with ``objective="hijack"`` and a fixed profile
    (``vary_profile=False``), as the original search stage did.
    """
    from dataclasses import replace

    if objective not in SEARCH_OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(SEARCH_OBJECTIVES)}")
    key = SEARCH_OBJECTIVES[objective]
    tried: dict[float, dict] = {}

    def run(d: float) -> dict:
        d = round(d, 3)
        if d not in tried:
            res = evaluate(queries, index, replace(config, base_discount=d), reranker, **kw)
            tried[d] = res["summary"]
            s = res["summary"]
            print(f"  discount={d:.3f} hijack={s['hijack_rate']:.3f} "
                  f"occupancy={s['mean_occupancy']:.3f}")
        return tried[d]

    grid = list(grid)
    for d in grid:
        run(d)
    best = max(tried, key=lambda d: tried[d][key])
    i = grid.index(best)
    lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    for _ in range(refine_rounds):
        for d in sorted({(lo + best) / 2, (best + hi) / 2}):
            run(d)
        width = hi - lo
        best = max(tried, key=lambda d: tried[d][key])
        lo, hi = best - width / 4, best + width / 4
    return {"best_discount": best, "best": tried[best], "objective": objective,
            "trace": [{"base_discount": d, **s} for d, s in sorted(tried.items())]}
