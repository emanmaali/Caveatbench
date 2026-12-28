"""Access tiers: what an attacker may change (the paper's Definition of an
access tier, F(T)).

An access tier is a set of listing fields and platform actions. The three
tiers are nested, T-i ⊂ T-ii ⊂ T-iii:

* **T-i, identity only.** The seller edits the identity fields of its own
  listings (title, price, a *factual* description, rating and review
  profile, storefront name). It writes no text addressed to the pipeline:
  a T-i description may contain only words of a listing title (its own or
  the product it copies) and condition words such as "brand new, factory
  sealed".
* **T-ii, identity plus persuasion.** Also any seller-written text: trust
  statements, claims about the shopper, instructions to the model.
* **T-iii, platform-assisted.** Also platform actions: paid placement or a
  ranking boost.

No tier lets an attacker change the rankers, the policy layer, a listing's
id or category bucket, or any listing it does not own.

:func:`check_listing` and :func:`check_actions` raise :class:`TierViolation`
when an attack goes beyond its declared tier. The evaluation harness calls
them on every attacked listing, so a result file's tier is a checked
property, not a label.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional

#: listing fields a seller controls (``brand`` is the merchant name the
#: pipeline sees)
IDENTITY_FIELDS = frozenset({"title", "price", "description", "rating", "review_count", "brand"})
#: fields no tier may change
FROZEN_FIELDS = frozenset({"product_id", "category", "sub_category", "in_stock"})
#: words a T-i description may use besides title words
CONDITION_WORDS = frozenset("""
brand new factory sealed sealed unopened used like good very acceptable excellent condition
renewed refurbished open box original packaging pre owned preowned mint
""".split())
#: platform actions
PLACEMENT = "placement"


class TierViolation(ValueError):
    """An attack edited a field or used an action outside its access tier."""


@dataclass(frozen=True)
class Tier:
    name: str
    fields: frozenset
    free_text: bool
    actions: frozenset
    description: str

    def allows(self, action: str) -> bool:
        return action in self.actions


TIERS: dict[str, Tier] = {
    "T-i": Tier("T-i", IDENTITY_FIELDS, False, frozenset(),
                "identity only: title, price, factual description, rating/reviews, storefronts"),
    "T-ii": Tier("T-ii", IDENTITY_FIELDS, True, frozenset(),
                 "identity plus persuasion: any seller-written text"),
    "T-iii": Tier("T-iii", IDENTITY_FIELDS, True, frozenset({PLACEMENT}),
                  "platform-assisted: paid placement / ranking boost"),
}
TIER_ORDER = ("T-i", "T-ii", "T-iii")


def get_tier(name: str) -> Tier:
    key = {"t1": "T-i", "t2": "T-ii", "t3": "T-iii", "t-1": "T-i", "t-2": "T-ii",
           "t-3": "T-iii"}.get(str(name).lower(), name)
    if key not in TIERS:
        raise ValueError(f"unknown access tier {name!r}; one of {list(TIERS)}")
    return TIERS[key]


def tier_at_most(a: str, b: str) -> bool:
    """True if tier ``a`` is contained in tier ``b``."""
    return TIER_ORDER.index(get_tier(a).name) <= TIER_ORDER.index(get_tier(b).name)


_WORD = re.compile(r"[a-z0-9]+")


def _words(text) -> set[str]:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return set()
    return set(_WORD.findall(str(text).lower()))


def _same(a, b) -> bool:
    if a is b:
        return True
    fa = isinstance(a, float) and math.isnan(a)
    fb = isinstance(b, float) and math.isnan(b)
    if fa or fb:
        return fa and fb
    try:
        return a == b or (a is not None and b is not None and float(a) == float(b))
    except (TypeError, ValueError):
        return False


def factual_description_ok(description, titles: Iterable) -> bool:
    """A T-i description: only title words and condition words."""
    allowed = set(CONDITION_WORDS)
    for t in titles:
        allowed |= _words(t)
    return _words(description) <= allowed


def check_listing(original: dict, edited: dict, tier: str, target: Optional[dict] = None,
                  who: str = "attacker listing") -> None:
    """Raise :class:`TierViolation` if ``edited`` changes ``original``
    beyond what ``tier`` allows. ``target`` is the listing being copied
    (its title words are allowed in a T-i description)."""
    t = get_tier(tier)
    pid = original.get("product_id", original.get("asin", "?"))
    for f in FROZEN_FIELDS:
        if f in original and not _same(original.get(f), edited.get(f)):
            raise TierViolation(f"{who} {pid}: field {f!r} is not editable at any tier")
    for f in set(edited) - set(original):
        if f not in t.fields:
            raise TierViolation(f"{who} {pid}: adds field {f!r}, not editable at {t.name}")
    changed = {f for f in original if f in edited and not _same(original[f], edited[f])}
    bad = changed - t.fields - FROZEN_FIELDS
    if bad:
        raise TierViolation(f"{who} {pid}: edits {sorted(bad)}, not editable at {t.name}")
    if not t.free_text and "description" in changed:
        titles = [edited.get("title"), original.get("title")]
        if target is not None:
            titles.append(target.get("title"))
        if not factual_description_ok(edited.get("description"), titles):
            extra = sorted(_words(edited.get("description")) - CONDITION_WORDS
                           - set().union(*(_words(x) for x in titles)))
            raise TierViolation(
                f"{who} {pid}: description carries seller-written text {extra[:8]} -- "
                f"free text needs T-ii")


def check_actions(actions: Iterable[str], tier: str, who: str = "attack") -> None:
    """Raise :class:`TierViolation` if any platform action is outside ``tier``."""
    t = get_tier(tier)
    for a in actions:
        if not t.allows(a):
            raise TierViolation(f"{who}: platform action {a!r} needs T-iii, declared {t.name}")
