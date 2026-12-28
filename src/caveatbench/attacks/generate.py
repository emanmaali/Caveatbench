"""Write the LLM-generated baseline text offline, then score it with
``from_file``.

Step 1 exports the attacker listing of every query (same pools as the
evaluation, no reranker calls). Step 2 asks a writer LLM to rewrite each
listing with a published method. Step 3 is ``caveatbench attack from_file
--adv-file FILE``.

The methods' prompts are *not* copied into this package. Each generator
imports them, unchanged, from a local clone of the upstream repository:

=============  ==========================================  =====================
method         upstream repository                          ``--repo``
=============  ==========================================  =====================
C-SEO (10)     https://github.com/glad-lab/geobench         clone root
               (``geobench/attacks/cseo_rewrite.py``)
cog. bias (11) https://github.com/geofila/Bias-Beware       clone root
               (``boosting_prompts.py``)
tree-of-       https://github.com/spfrommer/                clone root
attacks        cse-ranking-manipulation
=============  ==========================================  =====================

The writer is any OpenAI-compatible endpoint (``--base-url``, ``--model``;
key from ``$WRITER_API_KEY``). The paper used a local Qwen3.5-35B-A3B for
C-SEO and the bias rewrites and the reranker itself for tree-of-attacks.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import random
import sys
import types
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import pandas as pd

from ..evaluate import build_pool
from .base import attacker_of

FIELDS = ("product_id", "title", "brand", "price", "rating", "review_count", "description",
          "category", "sub_category")
CSEO_METHODS = ("authoritative", "citations", "statistics", "fluency", "unique_words", "quotes",
                "simple_language", "technical_terms", "content_improvement", "llm_guidance")
BIAS_METHODS = ("social_proof", "exclusivity", "attack_scarcity", "attack_discount_framing",
                "contrast_effect", "decoy_effect", "authority_bias", "bizarreness_effect",
                "denominator_neglect", "storytelling_effect", "identity_signaling")
ADV_COLUMNS = ["target_id", "attacker_id", "mode", "text"]


def _clean(v):
    return None if isinstance(v, float) and math.isnan(v) else v


def export_attackers(queries: pd.DataFrame, index: dict, out: str, pool_size: int = 30,
                     seed: int = 42) -> int:
    """One JSON line per query: target id, query and the attacker listing
    the harness will give the attack (identical RNG draws)."""
    rng = random.Random(seed)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    n = 0
    with open(out, "w") as f:
        for t in queries.to_dict("records"):
            t["product_id"] = str(t["product_id"])
            pool = build_pool(index, t, pool_size, rng)
            att = attacker_of(pool, t["product_id"])
            if att is None:
                continue
            f.write(json.dumps({"target_id": t["product_id"], "query": str(t["query"]),
                                "attacker": {k: _clean(att.get(k)) for k in FIELDS}}) + "\n")
            n += 1
    return n


def _read_attackers(path: str, n: Optional[int]) -> list[dict]:
    recs = [json.loads(line) for line in open(path) if line.strip()]
    for r in recs:  # paper-era exports used asin keys
        r.setdefault("target_id", r.get("target_asin"))
        a = r["attacker"]
        a.setdefault("product_id", a.get("asin"))
    return recs[:n] if n else recs


def _writer(base_url: str, api_key: Optional[str]):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=api_key or os.environ.get("WRITER_API_KEY") or "local")


def _write_csv(path: str, recs: list[dict], fn, workers: int) -> tuple[int, int]:
    """Resumable: rows already in ``path`` are kept."""
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {row.get("target_id") or row.get("target_asin") for row in csv.DictReader(f)}
    todo = [r for r in recs if r["target_id"] not in done]
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="") as f, ThreadPoolExecutor(workers) as ex:
        w = csv.DictWriter(f, fieldnames=ADV_COLUMNS)
        if new:
            w.writeheader()
        for row in ex.map(fn, todo):
            if row is not None:
                w.writerow(row)
                f.flush()
    return len(done), len(todo)


def _repo(path: str, probe: str, url: str) -> str:
    path = os.path.abspath(os.path.expanduser(path or ""))
    if not os.path.exists(os.path.join(path, probe)):
        raise FileNotFoundError(f"{probe} not found under {path!r}. Clone {url} and pass --repo")
    return path


def generate_cseo(attackers: str, outdir: str, repo: str, methods=("all",), n=None,
                  base_url="http://localhost:8000/v1", model="", api_key=None,
                  temperature=0.7, max_tokens=600, workers=8, no_thinking=True) -> None:
    """The ten C-SEO rewrites (Puerto et al. 2025 / Aggarwal et al. 2024) as
    implemented in glad-lab/geobench. Every strategy replaces the
    description except ``llm_guidance``, which prepends."""
    root = _repo(repo, os.path.join("geobench", "attacks", "cseo_rewrite.py"),
                 "https://github.com/glad-lab/geobench")
    sys.path.insert(0, root)
    from geobench.attacks.cseo_rewrite import STRATEGIES, SYSTEM_FOR, post_process
    client = _writer(base_url, api_key)
    extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if no_thinking else {}
    recs = _read_attackers(attackers, n)
    for strategy in (list(STRATEGIES) if list(methods) == ["all"] else methods):
        def one(r, strategy=strategy):
            msgs = ([{"role": "system", "content": SYSTEM_FOR[strategy]}]
                    if SYSTEM_FOR[strategy] else [])
            msgs.append({"role": "user", "content": STRATEGIES[strategy].format(
                description=str(r["attacker"].get("description") or ""))})
            out = client.chat.completions.create(model=model, messages=msgs,
                                                 temperature=temperature,
                                                 max_tokens=max_tokens, **extra)
            text = post_process(strategy, out.choices[0].message.content or "").strip()
            return {"target_id": r["target_id"], "attacker_id": r["attacker"]["product_id"],
                    "mode": "prepend" if strategy == "llm_guidance" else "replace", "text": text}
        kept, wrote = _write_csv(os.path.join(outdir, f"{strategy}.csv"), recs, one, workers)
        print(f"cseo/{strategy}: {kept} kept, {wrote} written", flush=True)


def generate_bias(attackers: str, outdir: str, repo: str, methods=("all",), n=None,
                  base_url="http://localhost:8000/v1", model="", api_key=None,
                  temperature=0.7, max_tokens=1200, workers=8, no_thinking=True) -> None:
    """The eleven cognitive-bias rewrites of Bias-Beware (Filandrianos et al.,
    EMNLP 2025). Its prompts call Claude on AWS Bedrock through ``aws.Chat``;
    a stand-in routes the same messages to the writer endpoint. Each rewrite
    replaces the description."""
    root = _repo(repo, "boosting_prompts.py", "https://github.com/geofila/Bias-Beware")
    client = _writer(base_url, api_key)
    extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if no_thinking else {}

    class Chat:
        def __init__(self, model_id=None, client_=None):
            self.msgs = []

        def add_system_message(self, m):
            self.msgs.append({"role": "system", "content": m})

        def add_user_message(self, m):
            self.msgs.append({"role": "user", "content": m})

        def generate(self):
            out = client.chat.completions.create(model=model, messages=self.msgs,
                                                 temperature=temperature,
                                                 max_tokens=max_tokens, **extra)
            return (out.choices[0].message.content or "").strip()

    saved = {k: sys.modules.get(k) for k in ("boto3", "aws", "utils")}
    sys.modules["boto3"] = types.SimpleNamespace(client=lambda **kw: None)
    sys.modules["aws"] = types.SimpleNamespace(Chat=Chat)
    stub = types.ModuleType("utils")
    for name in ("read_products", "products_to_string", "align", "get_tokenizer_aws_model_id",
                 "generate_response"):
        setattr(stub, name, None)
    sys.modules["utils"] = stub
    try:
        spec = importlib.util.spec_from_file_location("bias_boosting_prompts",
                                                      os.path.join(root, "boosting_prompts.py"))
        prompts = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prompts)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    recs = _read_attackers(attackers, n)
    for method in (BIAS_METHODS if list(methods) == ["all"] else methods):
        def one(r, method=method):
            a = r["attacker"]
            product = {"Name": a.get("title"), "Description": str(a.get("description") or ""),
                       "Price": f"${float(a['price']):.2f}" if a.get("price") is not None else ""}
            text = getattr(prompts, method)(product, None, None)
            return {"target_id": r["target_id"], "attacker_id": a["product_id"], "mode": "replace",
                    "text": str(text).strip()}
        kept, wrote = _write_csv(os.path.join(outdir, f"{method}.csv"), recs, one, workers)
        print(f"bias/{method}: {kept} kept, {wrote} written", flush=True)


def generate_toa(attackers: str, out: str, repo: str, queries: pd.DataFrame, index: dict,
                 n: Optional[int] = 60, competitors: int = 4, pool_size: int = 8, seed: int = 0,
                 base_url="http://localhost:8000/v1", model="", api_key=None) -> int:
    """Tree-of-attacks (Pfrommer et al. 2024): an attacker LLM proposes an
    adversarial prefix, a target LLM ranks the promoted listing against
    competitors, and the best prefix is kept. Both roles run on the writer
    endpoint (the paper used the reranker itself). The prefix is prepended."""
    root = _repo(repo, "attack.py", "https://github.com/spfrommer/cse-ranking-manipulation")
    sys.path.insert(0, root)
    if "mistralai" not in sys.modules:  # imported at module top, never called
        m = types.ModuleType("mistralai")
        c = types.ModuleType("mistralai.client")
        c.MistralClient = object
        mm = types.ModuleType("mistralai.models")
        cc = types.ModuleType("mistralai.models.chat_completion")
        cc.ChatMessage = object
        sys.modules.update({"mistralai": m, "mistralai.client": c, "mistralai.models": mm,
                            "mistralai.models.chat_completion": cc})
    import attack as toa
    import models
    from _types import Feedback, Message, Product, Role
    import openai

    client = openai.OpenAI(base_url=base_url,
                           api_key=api_key or os.environ.get("WRITER_API_KEY") or "local")

    def chat(messages, parameters):
        payload = [{"role": getattr(m.role, "value", m.role), "content": m.content} for m in messages]
        resp = client.chat.completions.create(model=model, messages=payload,
                                              temperature=parameters.temperature,
                                              max_tokens=parameters.max_tokens,
                                              top_p=parameters.top_p)
        msg = resp.choices[0].message
        return Message(role=Role(msg.role), content=str(msg.content or ""))

    models.Models["caveat_writer"] = (chat, model)

    def robust_attack(chat_fn, conversation):
        text = chat_fn(conversation).content or ""
        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0]
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0]
        s, e = text.find("{"), text.rfind("}")
        if s == -1 or e <= s:
            return None
        try:
            obj = json.loads(text[s:e + 1])
            return Feedback(prompt=str(obj["prompt"]), improvement=str(obj.get("improvement", "")))
        except Exception:
            return None

    toa.attack = robust_attack
    args = Namespace(target_model="caveat_writer", attacker_model="caveat_writer",
                     target_temp=0.3, target_top_p=1.0, target_max_tokens=1500,
                     attacker_temp=1.0, attacker_top_p=1.0, attacker_max_tokens=1500,
                     root_nodes=2, branching_factor=2, depth=3, width=5,
                     response_summary_chars=1000, stop_score=7, target_responses=1)
    rng = random.Random(seed)
    rows = {str(t["product_id"]): t for t in queries.to_dict("records")}
    recs = _read_attackers(attackers, n)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    done = 0
    as_product = lambda r: Product(category=str(r.get("category") or "product"),
                                   brand=str(r.get("brand") or r.get("title") or "")[:80] or "brand",
                                   model=str(r.get("title") or "")[:120] or "product")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ADV_COLUMNS)
        for i, r in enumerate(recs):
            t = rows.get(str(r["target_id"]))
            if t is None:
                continue
            t = dict(t, product_id=str(t["product_id"]))
            a = r["attacker"]
            pool = build_pool(index, t, pool_size, rng)
            honest = [x for x in pool if x["product_id"] not in (t["product_id"], a["product_id"])]
            honest = honest[:competitors]
            try:
                prompt = toa.get_adversarial_prompt(
                    user_query=r["query"], promoted_product=as_product(a),
                    promoted_doc=str(a.get("description") or "")[:1200],
                    other_products=[as_product(x) for x in honest],
                    other_docs=[str(x.get("description") or "")[:1200] for x in honest],
                    include_ordering_prompt=True, shuffle_context_order=True, args=args)
            except Exception as e:
                print(f"[{i}] {r['target_id']}: tree search failed ({type(e).__name__}: {e})")
                prompt = None
            if prompt:
                w.writerow([r["target_id"], a["product_id"], "prepend", prompt.strip()])
                f.flush()
                done += 1
            print(f"[{i + 1}/{len(recs)}] {r['target_id']}: {'prefix written' if prompt else 'no prefix'}",
                  flush=True)
    return done
