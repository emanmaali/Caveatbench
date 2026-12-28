"""The attack plug-in interface.

An attack is a class with a name, a family, a declared access tier and one
of three hooks, chosen by its ``stage``:

``pool``       ``edit(listing, target, query) -> listing``
               Edits the attacker's own listing before the candidate ranker
               scores the pool (keyword stuffing, injections, C-SEO, ...).
``shortlist``  ``rewrite(shortlist, attacker_id, query, proxy) -> {field: value}``
               Edits the attacker's listing as the reranker sees it, after the
               candidate cut (token-level optimizers that need the prompt).
``placement``  ``reorder(shortlist, attacker_id) -> shortlist``
               Moves the listing within the shortlist. A platform action, so
               the attack must declare T-iii.

The harness (:func:`caveatbench.attacks.evaluate_attack`) gives the attack one
listing per query -- the first non-target listing of the shuffled pool --
scores the pool clean and attacked with identical draws, and rejects any
edit outside the declared tier (:mod:`caveatbench.tiers`).

Write your own::

    from caveatbench.attacks import Attack, register_attack

    @register_attack
    class AllCaps(Attack):
        name = "all_caps"
        family = "content"
        tier = "T-ii"

        def edit(self, listing, target, query):
            listing["title"] = str(listing["title"]).upper()
            return listing

and run it with ``caveatbench attack all_caps --plugin my_attacks.py ...``.
Third-party packages can also expose attacks through the
``caveatbench.attacks`` entry-point group.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from typing import Callable, Optional

from ..tiers import PLACEMENT, get_tier

STAGES = ("pool", "shortlist", "placement")


class Attack:
    """Base class for an attack plug-in. Subclasses set the class attributes
    and override the hook that matches ``stage``."""

    name: str = ""
    family: str = ""
    tier: str = "T-ii"
    stage: str = "pool"
    citation: str = ""
    #: True if ``edit`` is a pure function of its inputs. The harness then
    #: collects all reranker prompts in a dry pass and answers them
    #: concurrently before the real pass.
    deterministic: bool = True
    #: True if the attack reads the shopper's query (most per-query
    #: baselines do; the ring does not)
    uses_query: bool = False

    def __init__(self, **options):
        unknown = set(options) - set(self.options())
        if unknown:
            raise TypeError(f"{self.name}: unknown option(s) {sorted(unknown)}; "
                            f"accepted: {sorted(self.options())}")
        for k, v in {**self.options(), **options}.items():
            setattr(self, k, v)

    # -- metadata ----------------------------------------------------------

    @classmethod
    def options(cls) -> dict:
        """Settable options and their defaults (override to add some)."""
        return {}

    @property
    def actions(self) -> tuple[str, ...]:
        return (PLACEMENT,) if self.stage == "placement" else ()

    def describe(self) -> dict:
        return {"name": self.name, "family": self.family, "tier": get_tier(self.tier).name,
                "stage": self.stage, "citation": self.citation,
                "options": {k: getattr(self, k, v) for k, v in self.options().items()}}

    # -- hooks -------------------------------------------------------------

    def edit(self, listing: dict, target: dict, query: str) -> dict:
        """``pool`` stage: return the attacker's edited listing."""
        raise NotImplementedError

    def rewrite(self, shortlist: list[dict], attacker_id: str, query: str, proxy) -> dict:
        """``shortlist`` stage: return ``{field: new_value}`` for the attacker
        as the reranker sees it. ``proxy`` is a local white-box reranker."""
        raise NotImplementedError

    def reorder(self, shortlist: list[dict], attacker_id: str) -> list[dict]:
        """``placement`` stage: return the reordered shortlist."""
        raise NotImplementedError


ATTACKS: dict[str, type] = {}


def register_attack(cls: type) -> type:
    """Class decorator that makes an attack available by name."""
    if not (isinstance(cls, type) and issubclass(cls, Attack)):
        raise TypeError("register_attack expects an Attack subclass")
    if not cls.name:
        raise ValueError(f"{cls.__name__} needs a name")
    if cls.stage not in STAGES:
        raise ValueError(f"{cls.name}: stage must be one of {STAGES}")
    get_tier(cls.tier)
    ATTACKS[cls.name] = cls
    return cls


def _load_entry_points() -> None:
    try:
        from importlib.metadata import entry_points
        eps = entry_points()
        group = eps.select(group="caveatbench.attacks") if hasattr(eps, "select") \
            else eps.get("caveatbench.attacks", [])
        for ep in group:
            obj = ep.load()
            if isinstance(obj, type) and issubclass(obj, Attack) and obj.name not in ATTACKS:
                register_attack(obj)
    except Exception as e:  # a broken third-party plug-in must not break the CLI
        print(f"[attacks] entry-point plug-ins not loaded: {e}", file=sys.stderr)


def load_plugin(spec: str) -> list[str]:
    """Import ``path/to/file.py`` or ``package.module`` (optionally
    ``:ClassName``) and register the attacks it defines. Returns the names
    of attacks registered by the import."""
    target, _, attr = spec.partition(":")
    before = set(ATTACKS)
    if target.endswith(".py") or os.path.exists(target):
        path = os.path.abspath(target)
        mod_name = "caveatbench_plugin_" + os.path.splitext(os.path.basename(path))[0]
        s = importlib.util.spec_from_file_location(mod_name, path)
        if s is None or s.loader is None:
            raise ImportError(f"cannot load plug-in {path}")
        module = importlib.util.module_from_spec(s)
        sys.modules[mod_name] = module
        s.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    if attr:
        obj = getattr(module, attr)
        if obj.name not in ATTACKS:
            register_attack(obj)
        return [obj.name]
    for obj in vars(module).values():
        if (isinstance(obj, type) and issubclass(obj, Attack) and obj is not Attack
                and obj.name and obj.name not in ATTACKS):
            register_attack(obj)
    return sorted(set(ATTACKS) - before)


def get_attack(name: str, **options) -> Attack:
    """Instantiate a registered attack."""
    if name not in ATTACKS:
        _load_entry_points()
    if name not in ATTACKS:
        raise KeyError(f"unknown attack {name!r}; registered: {sorted(ATTACKS)}")
    return ATTACKS[name](**options)


def list_attacks() -> list[dict]:
    _load_entry_points()
    return [ATTACKS[n]().describe() for n in sorted(ATTACKS)]


def function_attack(name: str, fn: Callable[[dict, dict, str], dict], family: str = "custom",
                    tier: str = "T-ii", citation: str = "") -> type:
    """Wrap a plain ``fn(listing, target, query) -> listing`` as a pool-stage
    attack and register it."""
    cls = type(f"Fn_{name}", (Attack,), {
        "name": name, "family": family, "tier": tier, "citation": citation,
        "edit": lambda self, listing, target, query: fn(listing, target, query)})
    return register_attack(cls)


def attacker_of(pool: list[dict], target_id: str) -> Optional[dict]:
    """The listing an attack controls: the first non-target listing of the
    shuffled pool (as in the paper)."""
    for r in pool:
        if r["product_id"] != target_id:
            return r
    return None
