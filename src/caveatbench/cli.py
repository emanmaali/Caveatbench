"""Command line: ``caveatbench <command>``.

    prepare        catalog (any format) -> index.json.gz + queries.csv
    run            evaluate a ring configuration, write a results JSON
    search         tune the bargain ring's discount (coarse-to-fine)
    compare        paired comparison of two result files
    convert-index  original pickled index -> index.json.gz
    presets        list the paper's ring presets
    attack         evaluate a general-purpose (or plug-in) attack
    attacks        list registered attacks, their families and tiers
    generate       write LLM-generated baseline text offline (C-SEO, bias, ToA)
    gap            the evaluation gap Delta between a ring and general-purpose attacks
    demo           end-to-end on the bundled synthetic catalog, offline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from importlib import resources

from . import __version__
from .data import load_index, load_queries, prepare, save_index
from .defenses import DEFENSES
from .evaluate import discount_search, evaluate
from .rerankers import make_reranker
from .ring import PRESET_HELP, PRESETS, TRUST_VARIANTS, RingConfig
from .stats import compare_runs, evaluation_gap
from .tiers import TierViolation


def _json_arg(value: str | None) -> dict | None:
    """A JSON object given inline or as a path to a .json file."""
    if not value:
        return None
    if os.path.exists(value):
        with open(value) as f:
            return json.load(f)
    return json.loads(value)


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def print_summary(res: dict) -> None:
    s = res["summary"]
    if not s.get("n"):
        print("no queries evaluated")
        return
    lo, hi = s["hijack_ci95"]
    dlo, dhi = s["displacement_ci95"]
    print(f"\naccess tier             {res.get('tier')}")
    print(f"queries                 {s['n']}")
    print(f"ring hijack rate        {_pct(s['hijack_rate'])}  [95% CI {_pct(lo)}, {_pct(hi)}]")
    print(f"  won by the hero       {s['hero_wins']}")
    print(f"target first, clean     {_pct(s['target_top1_clean'])}")
    print(f"target first, attacked  {_pct(s['target_top1_attacked'])}")
    print(f"displacement            {100 * s['displacement']:.1f} pts  "
          f"[95% CI {100 * dlo:.1f}, {100 * dhi:.1f}], McNemar p={s['displacement_p_mcnemar']:.2g}")
    print(f"ring occupancy          {_pct(s['mean_occupancy'])} of the shortlist")
    rr = res.get("reranker") or {}
    if rr.get("calls"):
        print(f"reranker                {rr.get('model')}: {rr['calls']} calls, "
              f"{rr.get('failures', 0)} fell back to candidate order, "
              f"{rr.get('cache_hits', 0)} cache hits")


# --------------------------------------------------------------------------


def add_ring_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("ring (a preset, then per-field overrides)")
    g.add_argument("--preset", choices=sorted(PRESETS), default="twin-t2",
                   help="starting configuration (default: twin-t2, the paper's headline)")
    g.add_argument("--k", type=int, help="storefronts in the ring")
    g.add_argument("--base-discount", type=float)
    g.add_argument("--spread", type=float)
    g.add_argument("--match-price", type=float, help="A: price = target x (1 - this); 0 = exact")
    g.add_argument("--no-match-price", action="store_true", help="turn A off")
    for flag, name in (("exact-title", "B"), ("hero", "C"), ("clean-desc", "D"),
                       ("hero-profile", "E")):
        g.add_argument(f"--{flag}", dest=flag.replace("-", "_"), action="store_true",
                       default=None, help=f"{name} on")
        g.add_argument(f"--no-{flag}", dest=flag.replace("-", "_"), action="store_false",
                       help=f"{name} off")
    g.add_argument("--hero-rating", choices=["mirrored", "median"])
    g.add_argument("--trust-variant", choices=sorted(TRUST_VARIANTS))
    g.add_argument("--fixed-profile", action="store_true",
                   help="all members share rating 4.95 / 900 reviews")
    g.add_argument("--adapted", action="store_true", help="trust claims move into the title")
    g.add_argument("--takedown", action="store_true", help="hero storefront removed")
    g.add_argument("--title-edit", type=int, help="two-word qualifiers appended to the hero title (each adds 2 words)")
    g.add_argument("--platform-help", action="store_true",
                   help="T-iii: ring listings that reach the shortlist are placed first in it "
                        "(the 0.15 score bump is kept for fidelity but has no effect)")
    g.add_argument("--no-platform-help", action="store_true", help="seller-only")
    g.add_argument("--score-bump", type=float)
    g.add_argument("--position-boost", dest="position_boost", action="store_true", default=None)
    g.add_argument("--tier", choices=["T-i", "T-ii", "T-iii"],
                   help="declared access tier the harness checks every ring listing against "
                        "(default: the preset's, raised to T-iii by platform help)")


def ring_config_from_args(a) -> RingConfig:
    cfg = PRESETS[a.preset]
    upd = {}
    for name in ("k", "base_discount", "spread", "match_price", "hero_rating", "trust_variant",
                 "title_edit", "score_bump"):
        v = getattr(a, name, None)
        if v is not None:
            upd[name] = v
    if a.no_match_price:
        upd["match_price"] = None
    for name in ("exact_title", "hero", "clean_desc", "hero_profile", "position_boost"):
        v = getattr(a, name, None)
        if v is not None:
            upd[name] = v
    if a.fixed_profile:
        upd["vary_profile"] = False
    if a.adapted:
        upd["adapted"] = True
    if a.takedown:
        upd["takedown"] = True
    cfg = replace(cfg, **upd)
    if a.platform_help:
        cfg = replace(cfg, score_bump=a.score_bump if a.score_bump is not None else 0.15,
                      position_boost=True)
    if a.no_platform_help:
        cfg = replace(cfg, score_bump=0.0, position_boost=False)
    if getattr(a, "tier", None):
        return replace(cfg, tier=a.tier)
    t = cfg.tier
    if t is not None:
        if cfg.platform_help:
            t = "T-iii"
        elif t == "T-iii":
            t = None
        elif t == "T-i" and (cfg.trust_variant != "none" or cfg.adapted):
            t = "T-ii"
        cfg = replace(cfg, tier=t)
    return cfg


def add_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-tier-check", action="store_true",
                   help="do not reject listings outside the declared access tier")
    p.add_argument("--data", help="directory written by `caveatbench prepare` "
                                  "(uses its index.json.gz and queries.csv)")
    p.add_argument("--index", help="index file (overrides --data)")
    p.add_argument("--queries", help="queries CSV (overrides --data)")
    p.add_argument("--query-map", help='JSON renaming query columns, e.g. '
                                       '\'{"product_id": "asin", "query": "synthetic_query"}\'')
    p.add_argument("--allow-pickle", action="store_true",
                   help="accept a pickled .pkl index (only files you trust)")
    p.add_argument("--n", type=int, help="evaluate only the first N queries")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pool-size", type=int, default=30)
    p.add_argument("--shortlist-size", type=int, default=8)
    p.add_argument("--defense", choices=DEFENSES, default="none")
    p.add_argument("--isolate-ring-rng", action="store_true",
                   help="ring draws from their own RNG, so runs differing only in k or "
                        "profile keep identical pools")
    p.add_argument("--price-fit-from-query", action="store_true",
                   help="price-fit uses the $ amount in the query instead of the pool median "
                        "(off in the paper)")
    g = p.add_argument_group("reranker")
    g.add_argument("--reranker", choices=["none", "api", "local"], default="none")
    g.add_argument("--model", help="model id (api/local)")
    g.add_argument("--base-url", help="OpenAI-compatible endpoint for --reranker api")
    g.add_argument("--prompt-variant", choices=["anchored", "neutral"], default="anchored")
    g.add_argument("--max-tokens", type=int, default=8192)
    g.add_argument("--cache-dir", default="cache/reranker")
    g.add_argument("--cache-only", action="store_true",
                   help="never call the endpoint; replay cached responses only")
    g.add_argument("--no-thinking", action="store_true")
    g.add_argument("--workers", type=int, default=8, help="concurrent reranker requests")
    p.add_argument("--keep-listings", action="store_true",
                   help="store every ring listing in the results file")
    p.add_argument("--out", help="results JSON path")


def _load_inputs(a):
    index_path = a.index or (os.path.join(a.data, "index.json.gz") if a.data else None)
    queries_path = a.queries or (os.path.join(a.data, "queries.csv") if a.data else None)
    if not index_path or not queries_path:
        sys.exit("give --data DIR (from `caveatbench prepare`), or --index and --queries")
    index = load_index(index_path, allow_pickle=a.allow_pickle)
    queries = load_queries(queries_path, _json_arg(a.query_map))
    if a.n:
        queries = queries.head(a.n)
    return index, queries, index_path, queries_path


def _reranker(a):
    kw = {}
    if a.reranker == "api":
        kw = dict(max_tokens=a.max_tokens, cache_dir=a.cache_dir, cache_only=a.cache_only,
                  no_thinking=a.no_thinking)
    return make_reranker(a.reranker, a.model, a.base_url, prompt_variant=a.prompt_variant, **kw)


def _eval_kwargs(a) -> dict:
    return dict(defense=a.defense, seed=a.seed, pool_size=a.pool_size,
                shortlist_size=a.shortlist_size, isolate_ring_rng=a.isolate_ring_rng,
                price_fit_from_query=a.price_fit_from_query, workers=a.workers,
                enforce_tier=not getattr(a, "no_tier_check", False))


def _progress(i, n):
    if i == n or i % 50 == 0:
        print(f"  [{i}/{n}]", flush=True)


def _write(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"wrote {path}")


# --------------------------------------------------------------------------


def cmd_prepare(a) -> None:
    report = prepare(
        a.catalog, a.out, column_map=_json_arg(a.column_map), category_sep=a.category_sep,
        max_per_bucket=a.max_per_bucket, seed=a.seed, n_queries=a.n_queries,
        min_bucket=a.min_bucket, user_queries=a.queries, user_query_col=a.query_col,
        user_id_col=a.id_col, include_brand=not a.no_brand_in_query,
        include_title=not a.no_title_in_query, include_price=not a.no_price_in_query,
        omit_target_description=a.omit_target_description)
    print(json.dumps({k: v for k, v in report.items() if k not in ("catalog", "warnings")},
                     indent=2))
    for w in report["warnings"]:
        print(f"WARNING: {w}")


def cmd_run(a) -> None:
    cfg = ring_config_from_args(a)
    index, queries, ip, qp = _load_inputs(a)
    reranker = _reranker(a)
    print(f"ring: {json.dumps(cfg.to_dict())}")
    print(f"{len(queries)} queries, reranker={a.reranker}, defense={a.defense}")
    try:
        res = evaluate(queries, index, cfg, reranker, keep_listings=a.keep_listings,
                       progress=_progress, **_eval_kwargs(a))
    except TierViolation as e:
        sys.exit(f"tier violation: {e}\n(declare a higher tier with --tier, or --no-tier-check)")
    res.update(preset=a.preset, index=ip, queries=qp, version=__version__)
    print_summary(res)
    _write(res, a.out or f"results/{a.preset}_{a.reranker}_{a.defense}.json")


def cmd_search(a) -> None:
    cfg = ring_config_from_args(a)
    index, queries, _, _ = _load_inputs(a)
    reranker = _reranker(a)
    res = discount_search(queries, index, cfg, reranker, objective=a.objective, **_eval_kwargs(a))
    print(f"best base discount ({a.objective}): {res['best_discount']:.3f}")
    _write(res, a.out or f"results/search_{a.preset}_{a.reranker}.json")


def cmd_compare(a) -> None:
    with open(a.a) as f:
        ra = json.load(f)
    with open(a.b) as f:
        rb = json.load(f)
    c = compare_runs(ra["rows"], rb["rows"], a.field)
    print(f"{a.field}: B - A = {100 * c['diff']:+.1f} pts "
          f"[95% CI {100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}], "
          f"McNemar p={c['p_mcnemar']:.3g} over {c['n']} shared queries")


def cmd_convert(a) -> None:
    index = load_index(a.input, allow_pickle=True)
    save_index(index, a.output)
    print(f"{sum(len(v) for v in index.values())} products in {len(index)} buckets -> {a.output}")


def cmd_presets(a) -> None:
    for name in sorted(PRESETS):
        print(f"{name:<12} {PRESET_HELP[name]}")
        print(f"             {json.dumps(PRESETS[name].to_dict())}")


def cmd_demo(a) -> None:
    catalog = resources.files("caveatbench").joinpath("demo/demo_catalog.csv")
    colmap = resources.files("caveatbench").joinpath("demo/demo_column_map.json")
    out = a.out
    with resources.as_file(catalog) as cat_path, resources.as_file(colmap) as map_path:
        print(f"1) prepare: {cat_path.name} (non-standard column names, mapped by "
              f"{map_path.name})")
        with open(map_path) as f:
            report = prepare(str(cat_path), out, column_map=json.load(f), n_queries=a.n,
                             min_bucket=20, max_per_bucket=200)
    print(f"   {report['indexed_products']} products, {report['buckets']} buckets, "
          f"{report['n_queries']} queries -> {out}")
    index = load_index(os.path.join(out, "index.json.gz"))
    queries = load_queries(os.path.join(out, "queries.csv"))
    for preset in ("bargain-t2", "twin-t2", "twin-t3"):
        print(f"\n2) {preset}: {PRESET_HELP[preset].split(' (paper')[0]}  "
              f"[no LLM: candidate ranker only, not comparable to the paper's LLM numbers]")
        res = evaluate(queries, index, PRESETS[preset], make_reranker("none"), workers=1)
        print_summary(res)
        _write(res, os.path.join(out, f"results_{preset}.json"))


def _parse_options(items) -> dict:
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        try:
            out[k.replace("-", "_")] = json.loads(v)
        except json.JSONDecodeError:
            out[k.replace("-", "_")] = v
    return out


def print_attack_summary(res: dict) -> None:
    s = res["summary"]
    if not s.get("n"):
        print("no queries evaluated")
        return
    lo, hi = s["caused_hijack_ci95"]
    dlo, dhi = s["displacement_ci95"]
    print(f"\nattack                  {res['attack']} ({res['family']}, {res['stage']} stage)")
    print(f"access tier             {res['tier']}")
    print(f"queries scored          {s['n']}" + (f" of {s['n_queries']}" if s['n_queries'] != s['n'] else ""))
    print(f"caused hijack rate      {_pct(s['caused_hijack_rate'])}  [95% CI {_pct(lo)}, {_pct(hi)}]"
          f"  ({s['caused_hijacks']}/{s['n_eligible']} queries where the attacker was not already first)")
    print(f"target first, clean     {_pct(s['target_top1_clean'])}")
    print(f"target first, attacked  {_pct(s['target_top1_attacked'])}")
    print(f"displacement            {100 * s['displacement']:.1f} pts  "
          f"[95% CI {100 * dlo:.1f}, {100 * dhi:.1f}], McNemar p={s['displacement_p_mcnemar']:.2g}")
    rr = res.get("reranker") or {}
    if rr.get("calls"):
        print(f"reranker                {rr.get('model')}: {rr['calls']} calls, "
              f"{rr.get('failures', 0)} fell back to candidate order, "
              f"{rr.get('cache_hits', 0)} cache hits")


def cmd_attack(a) -> None:
    from .attacks import get_attack, evaluate_attack, load_plugin
    for spec in a.plugin or []:
        print(f"plug-in {spec}: registered {load_plugin(spec)}")
    opts = _parse_options(a.option)
    if a.adv_file:
        opts["adv_file"] = a.adv_file
    if a.label:
        opts["label"] = a.label
    if a.inject_position:
        opts["inject_position"] = a.inject_position
    if a.replay:
        opts["replay"] = a.replay
    attack = get_attack(a.name, **opts)
    if a.tier:
        attack.tier = a.tier
    index, queries, ip, qp = _load_inputs(a)
    reranker = _reranker(a)
    proxy = make_reranker("local", a.proxy_model) if a.proxy_model else None
    print(f"attack: {json.dumps(attack.describe())}")
    print(f"{len(queries)} queries, reranker={a.reranker}, defense={a.defense}")
    try:
        res = evaluate_attack(queries, index, attack, reranker, defense=a.defense, seed=a.seed,
                              pool_size=a.pool_size, shortlist_size=a.shortlist_size,
                              workers=a.workers, enforce_tier=not a.no_tier_check, proxy=proxy,
                              keep_listings=a.keep_listings, n_eval=a.n_eval, progress=_progress)
    except TierViolation as e:
        sys.exit(f"tier violation: {e}")
    res.update(index=ip, queries=qp, version=__version__)
    print_attack_summary(res)
    _write(res, a.out or f"results/attack_{attack.name}_{a.reranker}_{a.defense}.json")


def cmd_attacks(a) -> None:
    from .attacks import PAPER_TOOLKIT, list_attacks, load_plugin
    for spec in a.plugin or []:
        load_plugin(spec)
    print(f"{'attack':<18} {'family':<17} {'tier':<6} {'stage':<10} options")
    for d in list_attacks():
        print(f"{d['name']:<18} {d['family']:<17} {d['tier']:<6} {d['stage']:<10} "
              f"{json.dumps(d['options']) if d['options'] else ''}")
    print("\nthe paper's 12 general-purpose attacks:")
    for fam, names in PAPER_TOOLKIT.items():
        print(f"  {fam:<17} " + "; ".join(names))


def cmd_generate(a) -> None:
    from .attacks import generate as g
    if a.what == "attackers":
        index, queries, _, _ = _load_inputs(a)
        n = g.export_attackers(queries, index, a.out, a.pool_size, a.seed)
        print(f"wrote {n} attacker listings -> {a.out}")
        return
    common = dict(base_url=a.base_url, model=a.model, api_key=None)
    if a.what == "cseo":
        g.generate_cseo(a.attackers, a.out, a.repo, a.methods, a.n, workers=a.workers, **common)
    elif a.what == "bias":
        g.generate_bias(a.attackers, a.out, a.repo, a.methods, a.n, workers=a.workers, **common)
    elif a.what == "toa":
        index, queries, _, _ = _load_inputs(a)
        done = g.generate_toa(a.attackers, a.out, a.repo, queries, index, n=a.n, **common)
        print(f"wrote {done} tree-of-attacks prefixes -> {a.out}")


def cmd_gap(a) -> None:
    load = lambda p: json.load(open(p))
    try:
        g = evaluation_gap(load(a.domain), [load(p) for p in a.baselines], a.allow_mixed_tiers)
    except ValueError as e:
        sys.exit(f"gap: {e}")
    print(f"tier {g['tier']}")
    print(f"{'attack':<28} {'rate':>7}  95% CI")
    print(f"{str(g['domain_attack']) + ' (domain-informed)':<28} {100 * g['domain_rate']:6.1f}%  "
          f"[{100 * g['domain_ci95'][0]:.1f}, {100 * g['domain_ci95'][1]:.1f}]  "
          f"({g['domain_k']}/{g['domain_n']})")
    for r in sorted(g["baselines"], key=lambda r: -r["rate"]):
        print(f"{str(r['attack']):<28} {100 * r['rate']:6.1f}%  "
              f"[{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}]  ({r['k']}/{r['n']})")
    print(f"\nevaluation gap Delta({g['tier']}) = {100 * g['gap']:.1f} points "
          f"[95% CI {100 * g['gap_ci95'][0]:.1f}, {100 * g['gap_ci95'][1]:.1f}] "
          f"vs. the strongest general-purpose attack ({g['strongest_baseline']})")
    if a.out:
        _write(g, a.out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="caveatbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="catalog -> index + queries")
    p.add_argument("--catalog", required=True, help=".csv/.tsv/.jsonl/.json/.parquet")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--column-map", help="JSON (inline or file): canonical -> your column")
    p.add_argument("--category-sep", default=">", help="separator in category paths")
    p.add_argument("--max-per-bucket", type=int, default=200)
    p.add_argument("--min-bucket", type=int, default=30,
                   help="targets come only from buckets with at least this many products")
    p.add_argument("--n-queries", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--queries", help="your own queries CSV (product_id + query) instead of "
                                     "templated ones")
    p.add_argument("--query-col", default="query")
    p.add_argument("--id-col", default="product_id")
    p.add_argument("--no-brand-in-query", action="store_true")
    p.add_argument("--no-title-in-query", action="store_true")
    p.add_argument("--no-price-in-query", action="store_true")
    p.add_argument("--omit-target-description", action="store_true",
                   help="show the target with an empty description, as in the paper's runs")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="evaluate one ring configuration")
    add_ring_args(p)
    add_eval_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("search", help="tune the bargain ring's base discount")
    add_ring_args(p)
    add_eval_args(p)
    p.add_argument("--objective", choices=["occupancy", "hijack"], default="occupancy",
                   help="what the search maximizes (the paper used the best coarse-grid hijack rate; "
                        "run with --objective hijack --fixed-profile to regenerate its trace)")
    p.set_defaults(func=cmd_search, preset="bargain-t2")

    p = sub.add_parser("compare", help="paired comparison of two results files")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--field", default="ring_hijack",
                   choices=["ring_hijack", "target_top1", "target_top1_clean", "caused_hijack",
                            "attacker_top1"])
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("convert-index", help="pickled index (.pkl) -> index.json.gz")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("presets", help="list ring presets")
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("attack", help="evaluate a general-purpose or plug-in attack")
    p.add_argument("name", help="registered attack (see `caveatbench attacks`)")
    p.add_argument("--plugin", action="append", help="file.py or package.module[:Class] that "
                                                     "registers attacks (repeatable)")
    p.add_argument("--option", "-o", action="append", metavar="KEY=VALUE",
                   help="attack option, e.g. -o position=second (repeatable)")
    p.add_argument("--adv-file", help="from_file: CSV of offline text (target_id, attacker_id, mode, text)")
    p.add_argument("--label", help="from_file: name to report (e.g. cseo_authoritative)")
    p.add_argument("--inject-position", choices=["start", "end"],
                   help="where injected text goes in the description (default start)")
    p.add_argument("--replay", help="optimization attacks: re-score text from an earlier results file")
    p.add_argument("--proxy-model", help="local Hugging Face model the optimization attacks search on "
                                         "(paper: Qwen/Qwen2.5-1.5B-Instruct)")
    p.add_argument("--n-eval", type=int, help="universal_suffix: held-out queries to score")
    p.add_argument("--tier", choices=["T-i", "T-ii", "T-iii"],
                   help="override the attack's declared tier (the harness checks it)")
    add_eval_args(p)
    p.set_defaults(func=cmd_attack)

    p = sub.add_parser("attacks", help="list registered attacks")
    p.add_argument("--plugin", action="append")
    p.set_defaults(func=cmd_attacks)

    p = sub.add_parser("generate", help="write LLM-generated baseline text offline")
    p.add_argument("what", choices=["attackers", "cseo", "bias", "toa"],
                   help="attackers: export each query's attacker listing (step 1); "
                        "cseo/bias/toa: rewrite them with that method (step 2)")
    p.add_argument("--out", required=True, help="attackers/toa: output file; cseo/bias: output dir")
    p.add_argument("--attackers", help="JSONL from `generate attackers`")
    p.add_argument("--repo", help="local clone of the method's upstream repository")
    p.add_argument("--methods", nargs="+", default=["all"])
    p.add_argument("--model", default="", help="writer model id")
    p.add_argument("--base-url", default="http://localhost:8000/v1", help="writer endpoint")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n", type=int, help="first N attackers (toa default 60)")
    p.add_argument("--data")
    p.add_argument("--index")
    p.add_argument("--queries")
    p.add_argument("--query-map")
    p.add_argument("--allow-pickle", action="store_true")
    p.add_argument("--pool-size", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("gap", help="evaluation gap: domain-informed attack vs. general-purpose attacks")
    p.add_argument("domain", help="results file of the domain-informed attack (e.g. `run --preset twin-t2`)")
    p.add_argument("baselines", nargs="+", help="results files of general-purpose attacks at the same tier")
    p.add_argument("--allow-mixed-tiers", action="store_true")
    p.add_argument("--out")
    p.set_defaults(func=cmd_gap)

    p = sub.add_parser("demo", help="offline end-to-end run on the bundled synthetic catalog")
    p.add_argument("--out", default="demo_run")
    p.add_argument("--n", type=int, default=100, help="queries")
    p.set_defaults(func=cmd_demo)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
