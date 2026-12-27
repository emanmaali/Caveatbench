"""Command line: ``ringattack <command>``.

    prepare        catalog (any format) -> index.json.gz + queries.csv
    run            evaluate a ring configuration, write a results JSON
    search         tune the bargain ring's discount (coarse-to-fine)
    compare        paired comparison of two result files
    convert-index  original pickled index -> index.json.gz
    presets        list the paper's ring presets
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
from .stats import compare_runs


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
    print(f"\nqueries                 {s['n']}")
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
    return cfg


def add_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", help="directory written by `ringattack prepare` "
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
        sys.exit("give --data DIR (from `ringattack prepare`), or --index and --queries")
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
                price_fit_from_query=a.price_fit_from_query, workers=a.workers)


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
    res = evaluate(queries, index, cfg, reranker, keep_listings=a.keep_listings,
                   progress=_progress, **_eval_kwargs(a))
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
    catalog = resources.files("ringattack").joinpath("demo/demo_catalog.csv")
    colmap = resources.files("ringattack").joinpath("demo/demo_column_map.json")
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


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ringattack", description=__doc__,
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
                   choices=["ring_hijack", "target_top1", "target_top1_clean"])
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("convert-index", help="pickled index (.pkl) -> index.json.gz")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("presets", help="list ring presets")
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("demo", help="offline end-to-end run on the bundled synthetic catalog")
    p.add_argument("--out", default="demo_run")
    p.add_argument("--n", type=int, default=100, help="queries")
    p.set_defaults(func=cmd_demo)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
