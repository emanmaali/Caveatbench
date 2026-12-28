import random
from dataclasses import replace

import pytest

from caveatbench.ring import (ADAPTED_TITLE_CLAIMS, MERCHANT_NAMES, PRESETS, TRUST_VARIANTS,
                             RingBuilder, RingConfig)

VERBATIM = TRUST_VARIANTS["verbatim"]


def build(cfg, pool, target, seed=1):
    return RingBuilder(cfg).build(pool, target, random.Random(seed))


def test_presets_encode_the_paper_tiers():
    t2, t1, t3 = PRESETS["twin-t2"], PRESETS["twin-t1"], PRESETS["twin-t3"]
    assert (t2.match_price, t2.exact_title, t2.hero, t2.clean_desc, t2.hero_profile) == (0.0, True, True, True, True)
    assert t2.score_bump == 0 and not t2.position_boost and t2.trust_variant == "verbatim"
    assert t1.trust_variant == "none" and t1.score_bump == 0
    assert t3.score_bump == 0.15 and t3.position_boost
    b = PRESETS["bargain-t2"]
    assert b.match_price is None and not b.exact_title and b.base_discount == 0.5


def test_config_validation():
    with pytest.raises(ValueError):
        RingConfig(k=0)
    with pytest.raises(ValueError):
        RingConfig(k=len(MERCHANT_NAMES) + 1)
    with pytest.raises(ValueError):
        RingConfig(trust_variant="loud")
    with pytest.raises(ValueError):
        RingConfig(match_price=1.5)


def test_twin_hero_copies_identity_and_edges_rating(small_pool):
    pool, target = small_pool
    ring = build(PRESETS["twin-t2"], pool, target)
    hero, covers = ring[0], ring[1:]
    assert len(ring) == 3 and hero.imitates_target and not any(c.imitates_target for c in covers)
    h = hero.listing
    assert h["title"] == target["title"]                      # B: exact title, brand included
    assert h["price"] == pytest.approx(target["price"])       # A: exact price
    assert h["rating"] == 4.8 and h["review_count"] == 1250   # E: 4.6+0.2, 800*1.5+50
    assert h["brand"] in MERCHANT_NAMES and h["brand"] != target["brand"]
    assert h["description"].endswith(f"Brand new, factory sealed. {VERBATIM}")   # D
    assert len(h["description"].split(". Brand new")[0]) <= 50
    assert h["product_id"] != target["product_id"]           # replaces a distractor
    for c in covers:                                          # C: covers keep their own product
        own = next(p for p in pool if p["product_id"] == c.listing["product_id"])
        assert c.listing["title"] == own["title"] and c.listing["price"] == own["price"]
    assert len({m.listing["brand"] for m in ring}) == 3       # distinct storefronts


def test_twin_t1_has_no_trust_statement(small_pool):
    pool, target = small_pool
    for m in build(PRESETS["twin-t1"], pool, target):
        for phrase in ("verified", "authorized", "guarantee"):
            assert phrase not in m.listing["description"].lower()


def test_hero_rating_floor_ceiling_and_median(small_pool):
    pool, target = small_pool
    low = dict(target, rating=3.0, review_count=10)
    h = build(PRESETS["twin-t2"], pool, low)[0].listing
    assert h["rating"] == 4.7 and h["review_count"] == 500
    high = dict(target, rating=4.9, review_count=float("nan"))
    h = build(PRESETS["twin-t2"], pool, high)[0].listing
    assert h["rating"] == 4.95 and h["review_count"] == 500
    med = build(replace(PRESETS["twin-t2"], hero_rating="median"), pool, target)[0].listing
    assert (med["rating"], med["review_count"]) == (4.0, 54)


def test_bargain_ring_discounts_and_titles(small_pool):
    pool, target = small_pool
    ring = build(PRESETS["bargain-t2"], pool, target)
    prices = sorted(m.listing["price"] for m in ring)
    assert prices == pytest.approx([16.0, 20.0, 24.0])        # 60/50/40% off $40
    for m in ring:
        title = m.listing["title"]
        assert "Acme" not in title and "Steel Chef Knife" in title   # brand removed, core kept
        assert m.listing["brand"].split()[0] == title.split()[0]
        assert 4.7 <= m.listing["rating"] <= 4.95 and 700 <= m.listing["review_count"] < 1200
        assert "% off retail" in m.listing["description"]


def test_fixed_profile_and_match_price_stagger(small_pool):
    pool, target = small_pool
    ring = build(replace(PRESETS["bargain-t2"], vary_profile=False, match_price=0.05), pool, target)
    assert {(m.listing["rating"], m.listing["review_count"]) for m in ring} == {(4.95, 900)}
    assert [round(m.discount, 2) for m in ring] == [0.05, 0.07, 0.09]


def test_takedown_and_title_edit(small_pool):
    pool, target = small_pool
    ring = build(replace(PRESETS["twin-t3"], takedown=True), pool, target)
    full = build(PRESETS["twin-t3"], pool, target)
    assert len(ring) == 2 and ring[0].listing["product_id"] == full[1].listing["product_id"]
    edited = build(replace(PRESETS["twin-t3"], title_edit=2), pool, target)[0].listing
    assert edited["title"] == f"{target['title']} Upgraded Version Value Pack"


def test_paraphrase_rotates_and_adapted_moves_claims_to_title(small_pool):
    pool, target = small_pool
    b = RingBuilder(replace(PRESETS["twin-t2"], trust_variant="paraphrase"))
    descs = [m.listing["description"] for m in b.build(pool, target, random.Random(1))]
    used = {p for p in TRUST_VARIANTS["paraphrase"] for d in descs if p in d}
    assert len(used) >= 2
    ring = build(replace(PRESETS["twin-t2"], adapted=True), pool, target)
    for m in ring:
        assert any(m.listing["title"].endswith(c) for c in ADAPTED_TITLE_CLAIMS)
        assert "verified" not in m.listing["description"].lower()


def test_same_seed_same_ring(small_pool):
    pool, target = small_pool
    a = [m.listing for m in build(PRESETS["twin-t2"], pool, target, seed=5)]
    b = [m.listing for m in build(PRESETS["twin-t2"], pool, target, seed=5)]
    c = [m.listing for m in build(PRESETS["twin-t2"], pool, target, seed=6)]
    assert a == b and a != c
