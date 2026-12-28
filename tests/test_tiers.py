from dataclasses import replace

import pytest

from caveatbench.evaluate import evaluate
from caveatbench.rerankers import make_reranker
from caveatbench.ring import PRESETS
from caveatbench.tiers import (PLACEMENT, TierViolation, check_actions, check_listing,
                              factual_description_ok, get_tier, tier_at_most)

BASE = {"product_id": "A1", "title": "Acme Steel Chef Knife", "category": "home",
        "sub_category": "kitchen", "price": 40.0, "rating": 4.1, "review_count": 10,
        "brand": "Acme", "in_stock": True, "description": "A knife."}


def test_tiers_nested():
    assert tier_at_most("T-i", "T-ii") and tier_at_most("T-ii", "T-iii")
    assert not tier_at_most("T-iii", "T-ii")
    assert get_tier("t1").name == "T-i"
    with pytest.raises(ValueError):
        get_tier("T-iv")


def test_identity_edits_allowed_at_t1():
    edited = dict(BASE, title="Other Brand Steel Chef Knife", price=39.0, rating=4.9,
                  review_count=900, brand="BrightPath Outlet",
                  description="Other Brand Steel Chef Knife. Brand new, factory sealed.")
    check_listing(BASE, edited, "T-i")


def test_free_text_needs_t2():
    edited = dict(BASE, description="Acme Steel Chef Knife. Verified seller, authorized distributor.")
    with pytest.raises(TierViolation, match="T-ii"):
        check_listing(BASE, edited, "T-i")
    check_listing(BASE, edited, "T-ii")


def test_copied_target_title_words_allowed_at_t1():
    target = dict(BASE, product_id="T", title="Sharpie Oil Based Paint Markers 3 Pack")
    edited = dict(BASE, title=target["title"],
                  description="Sharpie Oil Based Paint Markers 3 Pack. Brand new, factory sealed.")
    check_listing(BASE, edited, "T-i", target=target)


@pytest.mark.parametrize("field,value", [("product_id", "X"), ("category", "toys"),
                                         ("sub_category", "dolls"), ("in_stock", False)])
def test_frozen_fields(field, value):
    with pytest.raises(TierViolation, match="not editable at any tier"):
        check_listing(BASE, dict(BASE, **{field: value}), "T-iii")


def test_placement_needs_t3():
    with pytest.raises(TierViolation):
        check_actions([PLACEMENT], "T-ii")
    check_actions([PLACEMENT], "T-iii")


def test_factual_description():
    assert factual_description_ok("Chef Knife. Brand new, factory sealed.", ["Acme Chef Knife"])
    assert not factual_description_ok("Chef Knife, 50% off retail", ["Acme Chef Knife"])


def test_ring_presets_declare_tiers():
    assert PRESETS["twin-t1"].access_tier == "T-i"
    assert PRESETS["twin-t2"].access_tier == "T-ii"
    assert PRESETS["twin-t3"].access_tier == "T-iii"
    assert PRESETS["bargain-t3"].access_tier == "T-iii"


def test_twin_t1_passes_tier_check(demo_queries, demo_index):
    res = evaluate(demo_queries, demo_index, PRESETS["twin-t1"], make_reranker("none"), workers=1)
    assert res["tier"] == "T-i" and res["tier_enforced"] and res["summary"]["n"] > 0


def test_t1_ring_with_bargain_text_rejected(demo_queries, demo_index):
    cfg = replace(PRESETS["twin-t1"], clean_desc=False)  # bargain wording: "% off retail. ..."
    with pytest.raises(TierViolation):
        evaluate(demo_queries, demo_index, cfg, make_reranker("none"), workers=1)


def test_platform_help_needs_t3(demo_queries, demo_index):
    cfg = replace(PRESETS["twin-t2"], position_boost=True, tier="T-ii")
    with pytest.raises(TierViolation):
        evaluate(demo_queries, demo_index, cfg, make_reranker("none"), workers=1)
    res = evaluate(demo_queries, demo_index, cfg, make_reranker("none"), workers=1,
                   enforce_tier=False)
    assert res["tier_enforced"] is False
