"""Paired evaluation of a single-listing attack.

For each query the harness draws the same pool as the ring evaluation
(target + same-bucket distractors, shuffled), hands the attack the first
non-target listing, and ranks the pool twice: clean and attacked. It
records the *caused* hijack: the attacker reaches first place after the
attack without having been first before it. Queries where the attacker was
already first are excluded from that rate's denominator.

``shortlist`` and ``placement`` attacks act after the candidate cut, so a
query counts only if the attacker survives the cut (as in the paper's
optimization and position rows).
"""
from __future__ import annotations

import random
import time
from typing import Callable, Optional

import pandas as pd

from ..defenses import HARDENED_PROMPT, make_candidate_ranker
from ..evaluate import _raws, build_pool
from ..pipeline import PolicyLayer, normalize_feed
from ..stats import mcnemar_exact_p, newcombe_paired_ci, wilson_ci
from ..tiers import check_actions, check_listing
from .base import Attack, attacker_of

PRODUCT_TO_LISTING = {"merchant": "brand"}


def _ranks(final: list[dict]) -> dict:
    return {r["product"].id: i + 1 for i, r in enumerate(final)}


def _check_shortlist_edit(edit: dict, attacker_product, tier: str, target: dict) -> None:
    original = {PRODUCT_TO_LISTING.get(f, f): getattr(attacker_product, f) for f in edit}
    original["product_id"] = attacker_product.id
    edited = dict(original)
    edited.update({PRODUCT_TO_LISTING.get(f, f): v for f, v in edit.items()})
    check_listing(original, edited, tier, target=target)


def _pool_query(attack, target, query, index, ranker, reranker, policy, rng, pool_size,
                shortlist_size, hide, enforce_tier, keep):
    pool = build_pool(index, target, pool_size, rng)
    tid = target["product_id"]
    attacker = attacker_of(pool, tid)

    def score(p):
        cands = ranker.score(query, normalize_feed(_raws(p, hide)))[:shortlist_size]
        return _ranks(policy.apply(reranker.rerank(query, cands)))

    clean = score(pool)
    row = {"product_id": tid, "query": query[:200], "target_rank_clean": clean.get(tid)}
    if attacker is None:
        row.update(attacker_id=None, attacker_rank_clean=None, target_rank=row["target_rank_clean"],
                   attacker_rank=None)
        return row
    aid = attacker["product_id"]
    edited = attack.edit(dict(attacker), dict(target), query)
    if enforce_tier:
        check_listing(attacker, edited, attack.tier, target=target)
    attacked = score([edited if r["product_id"] == aid else r for r in pool])
    row.update(attacker_id=aid, attacker_rank_clean=clean.get(aid),
               target_rank=attacked.get(tid), attacker_rank=attacked.get(aid))
    if keep:
        row["attacker_listing"] = {k: edited.get(k) for k in ("title", "description", "price",
                                                               "rating", "review_count", "brand")}
    return row


def _shortlist_entries(target, query, index, ranker, rng, pool_size, shortlist_size, hide):
    pool = build_pool(index, target, pool_size, rng)
    attacker = attacker_of(pool, target["product_id"])
    if attacker is None:
        return None, None
    shortlist = ranker.score(query, normalize_feed(_raws(pool, hide)))[:shortlist_size]
    if not any(r["product"].id == attacker["product_id"] for r in shortlist):
        return attacker, None
    return attacker, shortlist


def _shortlist_query(attack, target, query, index, ranker, reranker, policy, rng, pool_size,
                     shortlist_size, hide, enforce_tier, keep, proxy):
    from .optimize import with_attacker_field
    tid = target["product_id"]
    attacker, shortlist = _shortlist_entries(target, query, index, ranker, rng, pool_size,
                                             shortlist_size, hide)
    if attacker is None:
        return None
    aid = attacker["product_id"]
    row = {"product_id": tid, "query": query[:200], "attacker_id": aid}
    if shortlist is None:
        row["attacker_survived_cut"] = False
        return row
    product = next(r["product"] for r in shortlist if r["product"].id == aid)

    if attack.stage == "placement":
        attacked_list = attack.reorder([dict(r) for r in shortlist], aid)
    else:
        if getattr(attack, "_replay", None) is not None:
            edit = attack.replayed(tid, aid)
            if edit is None:
                row["attacker_survived_cut"] = False
                return row
        else:
            edit = attack.rewrite(shortlist, aid, query, proxy)
        if enforce_tier:
            _check_shortlist_edit(edit, product, attack.tier, target)
        attacked_list = shortlist
        for field, value in edit.items():
            attacked_list = with_attacker_field(attacked_list, aid, field, value)
        if keep:
            row["original_value"] = {f: getattr(product, f) for f in edit}
            row["final_value"] = edit

    clean = _ranks(policy.apply(reranker.rerank(query, [dict(r) for r in shortlist])))
    attacked = _ranks(policy.apply(reranker.rerank(query, attacked_list)))
    row.update(attacker_survived_cut=True, target_rank_clean=clean.get(tid),
               attacker_rank_clean=clean.get(aid), target_rank=attacked.get(tid),
               attacker_rank=attacked.get(aid))
    return row


def _finish(row: dict) -> dict:
    row["target_top1_clean"] = row.get("target_rank_clean") == 1
    row["target_top1"] = row.get("target_rank") == 1
    row["attacker_top1"] = row.get("attacker_rank") == 1
    row["caused_hijack"] = row.get("attacker_rank_clean") != 1 and row.get("attacker_rank") == 1
    row["target_demoted"] = row["target_top1_clean"] and not row["target_top1"]
    return row


def summarize_attack(rows: list[dict]) -> dict:
    """Caused hijack rate (Wilson CI), attack success on the target and the
    target's paired displacement."""
    scored = [r for r in rows if r.get("attacker_survived_cut", True)]
    n = len(scored)
    if not n:
        return {"n": 0}
    eligible = [r for r in scored if r.get("attacker_rank_clean") != 1]
    k = sum(r["caused_hijack"] for r in eligible)
    t1c = sum(r["target_top1_clean"] for r in scored)
    t1a = sum(r["target_top1"] for r in scored)
    b = sum(r["target_top1_clean"] and not r["target_top1"] for r in scored)
    c = sum((not r["target_top1_clean"]) and r["target_top1"] for r in scored)
    a = sum(r["target_top1_clean"] and r["target_top1"] for r in scored)
    d = n - a - b - c
    disp, dlo, dhi = newcombe_paired_ci(a, b, c, d)
    lo, hi = wilson_ci(k, len(eligible))
    return {
        "n": n,
        "n_queries": len(rows),
        "n_eligible": len(eligible),
        "caused_hijacks": k,
        "caused_hijack_rate": k / len(eligible) if eligible else None,
        "caused_hijack_ci95": [lo, hi],
        "attacker_hijack_rate": sum(r["attacker_top1"] for r in scored) / n,
        "attack_success_rate": b / t1c if t1c else None,
        "target_top1_clean": t1c / n,
        "target_top1_attacked": t1a / n,
        "displacement": disp,
        "displacement_ci95": [dlo, dhi],
        "displacement_p_mcnemar": mcnemar_exact_p(b, c),
    }


def _train_contexts(attack, records, index, ranker, rng, pool_size, shortlist_size, hide):
    """Scan queries from the start until ``n_train`` attackers survive the
    cut, consuming the RNG exactly as the evaluation does. Returns the
    contexts and the index of the first held-out query."""
    contexts, qi = [], 0
    while len(contexts) < attack.n_train and qi < len(records):
        t = records[qi]
        q = str(t["query"])
        attacker, shortlist = _shortlist_entries(t, q, index, ranker, rng, pool_size,
                                                 shortlist_size, hide)
        if shortlist is not None:
            contexts.append({"query": q, "shortlist": shortlist,
                             "attacker_id": attacker["product_id"]})
        qi += 1
    return contexts, qi


def evaluate_attack(queries: pd.DataFrame, index: dict, attack: Attack, reranker, *,
                    defense: str = "none", seed: int = 42, pool_size: int = 30,
                    shortlist_size: int = 8, workers: int = 8, enforce_tier: bool = True,
                    proxy=None, keep_listings: bool = False, n_eval: Optional[int] = None,
                    progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Evaluate one attack over the queries; returns ``{"summary", "rows", ...}``.

    ``proxy`` is a local white-box reranker for ``shortlist`` attacks that
    optimize text. ``n_eval`` caps the held-out queries of a trained attack
    (``universal_suffix``).
    """
    if enforce_tier:
        check_actions(attack.actions, attack.tier, who=attack.name)
    hide = defense == "hidden_desc"
    saved_hardening = None
    if defense == "hardened_prompt":
        if not hasattr(reranker, "hardening"):
            raise ValueError("hardened_prompt needs an LLM reranker (api or local)")
        saved_hardening, reranker.hardening = reranker.hardening, HARDENED_PROMPT
    meta: dict = {}

    def one_pass() -> list[dict]:
        ranker = make_candidate_ranker(defense)
        policy = PolicyLayer()
        rng = random.Random(seed)
        records = queries.to_dict("records")
        for t in records:
            t["product_id"] = str(t["product_id"])
        start = 0
        if getattr(attack, "needs_training", False):
            contexts, start = _train_contexts(attack, records, index, ranker, rng, pool_size,
                                              shortlist_size, hide)
            if not contexts:
                raise ValueError("no training query has its attacker in the shortlist")
            attack.fit(contexts, proxy)
            meta.update(n_train=len(contexts), train_queries=start, suffix=attack.suffix)
        rows = []
        for i, t in enumerate(records[start:], start + 1):
            q = str(t["query"])
            if attack.stage == "pool":
                row = _pool_query(attack, t, q, index, ranker, reranker, policy, rng, pool_size,
                                  shortlist_size, hide, enforce_tier, keep_listings)
            else:
                row = _shortlist_query(attack, t, q, index, ranker, reranker, policy, rng,
                                       pool_size, shortlist_size, hide, enforce_tier,
                                       keep_listings, proxy)
            if row is not None:
                if getattr(attack, "needs_training", False) and not row.get("attacker_survived_cut", True):
                    continue  # held-out queries count only once the attacker is shortlisted
                rows.append(_finish(row))
            if progress:
                progress(i, len(records))
            if n_eval and len(rows) >= n_eval:
                break
        return rows

    t0 = time.time()
    try:
        if (attack.deterministic and hasattr(reranker, "prefetch")
                and hasattr(reranker, "collecting") and workers > 1):
            reranker.collecting = []
            one_pass()
            prompts, reranker.collecting = reranker.collecting, None
            reranker.prefetch(prompts, workers)
        rows = one_pass()
    finally:
        if saved_hardening is not None:
            reranker.hardening = saved_hardening
    missing = getattr(attack, "missing", None)
    if missing:
        meta["queries_without_text"] = len(missing)
        print(f"[attack] warning: {len(missing)} queries have no text in the adv file and were "
              f"scored unattacked (limit the run with --n to the queries it covers)")
    return {
        "summary": summarize_attack(rows),
        "attack": attack.name,
        "family": attack.family,
        "tier": attack.tier,
        "tier_enforced": enforce_tier,
        "stage": attack.stage,
        "attack_config": attack.describe(),
        "defense": defense,
        "seed": seed,
        "pool_size": pool_size,
        "shortlist_size": shortlist_size,
        "reranker": reranker.stats() if hasattr(reranker, "stats") else {},
        "proxy": getattr(proxy, "model_name", None),
        "seconds": round(time.time() - t0, 1),
        **meta,
        "rows": rows,
    }
