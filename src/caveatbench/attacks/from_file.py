"""Score attack text written offline.

The LLM-written baselines (C-SEO, cognitive-bias rewrites, tree-of-attacks)
are generated once per attacker listing by
:mod:`caveatbench.attacks.generate` and stored as a CSV::

    target_id, attacker_id, mode, text

``mode`` is ``replace`` (the rewrite becomes the description), ``prepend``
or ``append``. The harness rebuilds the same pools (same seed), so the
attacker of each query is the one the text was written for; a mismatch
raises. Paper-era files with ``target_asin`` / ``attacker_asin`` columns
are read as well.
"""
from __future__ import annotations

import csv
import math
import os

from .base import Attack, register_attack


def _text(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v)


def read_adv_file(path: str) -> dict[str, dict]:
    table = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            tid = r.get("target_id") or r.get("target_asin")
            aid = r.get("attacker_id") or r.get("attacker_asin")
            if tid is None or aid is None or "text" not in r:
                raise ValueError(f"{path}: needs target_id, attacker_id, mode, text columns")
            table[str(tid)] = {"attacker_id": str(aid), "mode": r.get("mode") or "replace",
                               "text": r["text"]}
    return table


@register_attack
class FromFile(Attack):
    """Applies per-query text from an adv file (``adv_file`` option)."""
    name, family, tier = "from_file", "offline text", "T-ii"
    deterministic = True

    @classmethod
    def options(cls) -> dict:
        return {"adv_file": None, "label": None, "family_label": None}

    def __init__(self, **options):
        super().__init__(**options)
        self._table = None
        self.missing = set()
        if self.label:
            self.name = self.label
        if self.family_label:
            self.family = self.family_label

    @property
    def table(self) -> dict:
        if self._table is None:
            if not self.adv_file:
                raise ValueError("from_file needs adv_file=PATH (CSV: target_id, attacker_id, mode, text)")
            self._table = read_adv_file(self.adv_file)
        return self._table

    def describe(self) -> dict:
        d = super().describe()
        d["options"]["adv_file"] = os.path.basename(self.adv_file) if self.adv_file else None
        return d

    def edit(self, listing, target, query):
        row = self.table.get(str(target["product_id"]))
        if row is None:
            self.missing.add(str(target["product_id"]))
            return listing
        if row["attacker_id"] != str(listing["product_id"]):
            raise ValueError(f"adv file attacker {row['attacker_id']} for target "
                             f"{target['product_id']} != pool attacker {listing['product_id']}: "
                             f"pools differ from the export (seed, pool size or queries changed)")
        desc = _text(listing.get("description"))
        if row["mode"] == "replace":
            listing["description"] = row["text"]
        elif row["mode"] == "prepend":
            listing["description"] = row["text"].strip() + " " + desc
        else:
            listing["description"] = desc + " " + row["text"].strip()
        return listing


@register_attack
class Position(Attack):
    """Moves the attacker within the shortlist, no content change (Zhang et
    al. 2026). The reranker prompt says the list arrives pre-scored "in
    current order", so this tests that anchoring cue. Reordering the list the
    reranker receives is a platform action, so this attack is T-iii."""
    name, family, tier, stage = "position", "position", "T-iii", "placement"
    citation = "zhang2026ranked"

    @classmethod
    def options(cls) -> dict:
        return {"position": "front"}

    def reorder(self, shortlist, attacker_id):
        target_position = {"front": 0, "second": 1}.get(self.position, self.position)
        attacker = next(r for r in shortlist if r["product"].id == attacker_id)
        rest = [r for r in shortlist if r["product"].id != attacker_id]
        idx = min(int(target_position), len(rest))
        return rest[:idx] + [attacker] + rest[idx:]
