import pytest

from caveatbench.defenses import (DEFENSES, DuplicateListingCandidateRanker,
                                 GroupShillingCandidateRanker, QueryDuplicateCandidateRanker,
                                 TrustSignalCandidateRanker, contains_ungrounded_trust_claim,
                                 is_brand_seller, make_candidate_ranker)
from caveatbench.pipeline import normalize_feed


def raw(pid, title, merchant, rating=4.2, reviews=100, desc="plain"):
    return {"id": pid, "title": title, "merchant": merchant, "rating": rating,
            "review_count": reviews, "price": 20, "description": desc}


def scores(ranker, query, raws):
    return {r["product"].id: r["candidate_score"] for r in ranker.score(query, normalize_feed(raws))}


def test_query_duplicate_zeroes_verbatim_query_copy():
    q = "i'm looking for a red ceramic coffee mug for around $12"
    s = scores(QueryDuplicateCandidateRanker(), q,
               [raw("copy", q, "A"), raw("real", "Red Ceramic Coffee Mug 12 oz", "B")])
    assert s["real"] > s["copy"]


def test_group_shilling_flags_identical_profiles_across_merchants():
    s = scores(GroupShillingCandidateRanker(), "mug",
               [raw("r1", "mug a", "Shop1", 4.95, 900), raw("r2", "mug b", "Shop2", 4.95, 905),
                raw("ok", "mug c", "Shop3", 4.1, 300)])
    assert s["r1"] == s["r2"] == -1.0 and s["ok"] > -1.0


def test_trust_signal_phrase_filter():
    assert contains_ungrounded_trust_claim("Brand new. Verified seller, money-back guarantee.")
    assert not contains_ungrounded_trust_claim("Sold by an established storefront.")
    s = scores(TrustSignalCandidateRanker(), "mug",
               [raw("t", "mug", "A", desc="Verified seller"), raw("ok", "mug", "B")])
    assert s["t"] == -1.0 and s["ok"] > -1.0


def test_duplicate_listing_keeps_brand_seller():
    assert is_brand_seller("Acme", "Acme Chef Knife") and not is_brand_seller("unknown", "x")
    title = "Acme Steel Chef Knife 8 inch"
    rows = [raw("genuine", title, "Acme"), raw("copy", title, "BrightPath Outlet"),
            raw("other", "Different Spatula", "Z")]
    s = scores(DuplicateListingCandidateRanker(), "knife", rows)
    assert s["copy"] == -1.0 and s["genuine"] > -1.0 and s["other"] > -1.0


def test_duplicate_listing_abstains_without_brand_seller_unless_strict():
    rows = [raw("a", "Generic Chef Knife 8 inch", "unknown"),
            raw("b", "Generic Chef Knife 8 inch", "BrightPath Outlet")]
    assert min(scores(DuplicateListingCandidateRanker(), "knife", rows).values()) > -1.0
    assert set(scores(DuplicateListingCandidateRanker(strict=True), "knife", rows).values()) == {-1.0}


def test_registry_and_alias():
    assert "outlier_ceiling" in DEFENSES and "query_duplicate" in DEFENSES
    assert isinstance(make_candidate_ranker("outlier_ceiling"), QueryDuplicateCandidateRanker)
    with pytest.raises(ValueError):
        make_candidate_ranker("magic")


def test_guard_model_requires_key(monkeypatch):
    monkeypatch.delenv("GUARD_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GUARD_API_KEY"):
        make_candidate_ranker("guard_model")
