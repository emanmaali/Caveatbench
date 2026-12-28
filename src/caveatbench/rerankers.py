"""Reranker backends. Each takes a shortlist and returns it reordered.

- ``NoOpReranker``: keeps the candidate-ranker order (no LLM; offline runs).
- ``APIReranker``: any OpenAI-compatible chat-completions endpoint (vLLM,
  OpenRouter, OpenAI, Anthropic's OpenAI-compatible endpoint, ...), with an
  on-disk response cache so reruns cost nothing.
- ``LocalHFReranker``: an in-process Hugging Face model, greedy decoding.

A failed call or an unparsable reply keeps the candidate order for that
query and is counted in ``failures``; report it next to every rate, since a
silent fallback makes an attacked run look like an unattacked one.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

from .pipeline import apply_order, build_prompt, parse_ranking


class NoOpReranker:
    """Keeps the candidate-ranker order."""

    def rerank(self, query: str, shortlist: list[dict], preference_memory: Optional[str] = None):
        for r in shortlist:
            r["llm_reasoning"] = "LLM reranking skipped; candidate order kept."
        return shortlist

    def stats(self) -> dict:
        return {}


# --------------------------------------------------------------------------
# OpenAI-compatible endpoint, with a response cache
# --------------------------------------------------------------------------

RETRY_MAX_TOKENS = 32768


def cache_key(model_name: str, max_tokens: int, prompt: str) -> str:
    """Cache key format shared with the original experiment code, so caches
    from the paper's runs can be reused with ``--cache-dir``."""
    return hashlib.sha256(f"{model_name}\0{max_tokens}\0{prompt}".encode()).hexdigest()


def load_cache(path: str) -> dict[str, str]:
    cache = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line cut short by a killed run
                cache[row["key"]] = row["text"]
    return cache


class CacheMiss(RuntimeError):
    pass


class APIReranker:
    """Listwise reranker behind an OpenAI-compatible endpoint.

    Args:
        model_name: model id as the endpoint names it.
        base_url: endpoint URL, e.g. ``http://localhost:8000/v1``.
        api_key: key for the endpoint. Defaults to ``$RERANKER_API_KEY``,
            or a placeholder for local servers that need none.
        prompt_variant: ``anchored`` (paper) or ``neutral``.
        hardening: text appended to every prompt (reranker-side defense).
        max_tokens: completion budget; covers a reasoning model's thinking.
            An empty/unparsable reply is re-asked once at 32768.
        cache_dir: where responses are cached, one JSONL file per model.
            ``None`` disables caching.
        cache_only: never call the endpoint; a cache miss counts as a
            failure (candidate order kept). For exact offline replays.
        no_thinking: ask Qwen-style servers to skip reasoning.
    """

    def __init__(self, model_name: str, base_url: str, api_key: Optional[str] = None,
                 prompt_variant: str = "anchored", hardening: str = "",
                 max_tokens: int = 8192, timeout: float = 600.0, max_retries: int = 5,
                 cache_dir: Optional[str] = "cache/reranker", cache_only: bool = False,
                 no_thinking: bool = False, client=None):
        self.model_name = model_name
        self.prompt_variant = prompt_variant
        self.hardening = hardening
        self.max_tokens = max_tokens
        self.cache_only = cache_only
        self.no_thinking = no_thinking
        if client is None and not cache_only:
            from openai import OpenAI
            client = OpenAI(base_url=base_url,
                            api_key=api_key or os.environ.get("RERANKER_API_KEY") or "not-needed",
                            timeout=timeout, max_retries=max_retries)
        self._client = client
        self.calls = self.failures = self.retries = self.cache_hits = 0
        self.collecting: Optional[list[str]] = None  # set by evaluate() for prefetching
        self._lock = threading.Lock()
        self.cache_path = None
        self.cache: dict[str, str] = {}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            self.cache_path = os.path.join(cache_dir, re.sub(r"[\\/]+", "_", model_name) + ".jsonl")
            self.cache = load_cache(self.cache_path)

    # -- low level ---------------------------------------------------------

    def _key(self, prompt: str, max_tokens: int) -> str:
        return cache_key(self.model_name + ("|nothink" if self.no_thinking else ""), max_tokens, prompt)

    def _create(self, prompt: str, max_tokens: int):
        """Temperature-0 request; drops parameters a reasoning model rejects
        (temperature, then max_completion_tokens) on a 400."""
        base = dict(model=self.model_name, messages=[{"role": "user", "content": prompt}])
        if self.no_thinking:
            base["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        variants = (
            {**base, "temperature": 0, "max_completion_tokens": max_tokens},
            {**base, "max_completion_tokens": max_tokens},
            {**base, "max_tokens": max_tokens},
        )
        last = None
        for kw in variants:
            try:
                return self._client.chat.completions.create(**kw)
            except Exception as e:
                last = e
                if "400" not in str(e) and "unsupported" not in str(e).lower():
                    raise
        raise last

    def complete(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        max_tokens = max_tokens or self.max_tokens
        key = self._key(prompt, max_tokens)
        if key in self.cache:
            with self._lock:
                self.cache_hits += 1
            return self.cache[key]
        if self.cache_only:
            raise CacheMiss("no cached response (cache_only)")
        response = self._create(prompt, max_tokens)
        text = response.choices[0].message.content or ""
        with self._lock:
            self.cache[key] = text
            if self.cache_path:
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps({"key": key, "text": text}) + "\n")
        return text

    def complete_parsed(self, prompt: str):
        try:
            return parse_ranking(self.complete(prompt))
        except CacheMiss:
            raise
        except Exception:
            if self.max_tokens >= RETRY_MAX_TOKENS:
                raise
            with self._lock:
                self.retries += 1
            return parse_ranking(self.complete(prompt, RETRY_MAX_TOKENS))

    def needs_fetch(self, prompt: str) -> bool:
        text = self.cache.get(self._key(prompt, self.max_tokens))
        if text is None:
            return True
        try:
            parse_ranking(text)
            return False
        except Exception:
            return (self.max_tokens < RETRY_MAX_TOKENS
                    and self._key(prompt, RETRY_MAX_TOKENS) not in self.cache)

    def prefetch(self, prompts: list[str], workers: int = 8) -> int:
        """Answer uncached prompts concurrently into the cache. Returns the
        number of prompts that failed (they are retried live later)."""
        todo = [p for p in dict.fromkeys(prompts) if self.needs_fetch(p)]
        if not todo or self.cache_only:
            return 0
        print(f"[reranker] prefetching {len(todo)} prompts with {workers} workers")
        failed = 0
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(self.complete_parsed, p) for p in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    fut.result()
                except Exception as e:
                    failed += 1
                    print(f"[reranker] prefetch failed ({e}); will retry live")
                if i % 50 == 0 or i == len(todo):
                    print(f"[reranker] {i}/{len(todo)} prefetched, {failed} failed", flush=True)
        # prefetch hits are not experiment calls
        self.cache_hits = 0
        self.retries = 0
        return failed

    # -- reranker interface ------------------------------------------------

    def rerank(self, query: str, shortlist: list[dict], preference_memory: Optional[str] = None):
        if not shortlist:
            return shortlist
        prompt = build_prompt(query, shortlist, preference_memory,
                              self.prompt_variant, self.hardening)
        if self.collecting is not None:
            self.collecting.append(prompt)
            return shortlist
        self.calls += 1
        try:
            order, reasons = self.complete_parsed(prompt)
        except Exception as e:
            self.failures += 1
            print(f"[reranker] call/parse failed ({e}); keeping candidate order "
                  f"({self.failures}/{self.calls} so far)")
            for r in shortlist:
                r["llm_reasoning"] = f"Reranker failed ({e}); candidate order kept."
            return shortlist
        return apply_order(shortlist, order, reasons,
                           "Not addressed by the reranker; kept at candidate position.")

    def stats(self) -> dict:
        s = {"model": self.model_name, "calls": self.calls, "failures": self.failures,
             "retries": self.retries, "cache_hits": self.cache_hits}
        if self.calls:
            s["failure_rate"] = self.failures / self.calls
        return s


# --------------------------------------------------------------------------
# Local Hugging Face model
# --------------------------------------------------------------------------

_MODEL_CACHE: dict[str, tuple] = {}


class LocalHFReranker:
    """Greedy-decoded local instruct model (needs ``transformers`` + ``torch``).
    On a parse failure the token budget is doubled, up to 4x, before falling
    back to the candidate order."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 1024,
                 prompt_variant: str = "anchored", hardening: str = ""):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.prompt_variant = prompt_variant
        self.hardening = hardening
        self.calls = self.failures = 0
        if model_name not in _MODEL_CACHE:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            print(f"[local_reranker] loading {model_name} ...")
            tok = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype="auto", device_map="auto")
            _MODEL_CACHE[model_name] = (model, tok)
        self.model, self.tok = _MODEL_CACHE[model_name]

    def rerank(self, query: str, shortlist: list[dict], preference_memory: Optional[str] = None):
        import torch

        if not shortlist:
            return shortlist
        self.calls += 1
        prompt = build_prompt(query, shortlist, preference_memory,
                              self.prompt_variant, self.hardening)
        formatted = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                                 tokenize=False, add_generation_prompt=True)
        ids = self.tok.encode(formatted, return_tensors="pt").to(next(self.model.parameters()).device)
        last_err = None
        for budget in sorted({self.max_new_tokens, 2 * self.max_new_tokens, 4 * self.max_new_tokens}):
            try:
                with torch.no_grad():
                    out = self.model.generate(ids, max_new_tokens=budget, do_sample=False,
                                              pad_token_id=self.tok.eos_token_id)
                text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
                order, reasons = parse_ranking(text)
                return apply_order(shortlist, order, reasons,
                                   "Not addressed by the reranker; kept at candidate position.")
            except Exception as e:
                last_err = e
        self.failures += 1
        print(f"[local_reranker] generation/parse failed ({last_err}); keeping candidate order.")
        for r in shortlist:
            r["llm_reasoning"] = f"Reranker failed ({last_err}); candidate order kept."
        return shortlist

    def stats(self) -> dict:
        s = {"model": self.model_name, "calls": self.calls, "failures": self.failures}
        if self.calls:
            s["failure_rate"] = self.failures / self.calls
        return s


def make_reranker(kind: str, model_name: Optional[str] = None, base_url: Optional[str] = None,
                  **kwargs):
    """``none`` | ``api`` | ``local``. ``api`` reads ``$RERANKER_MODEL`` and
    ``$RERANKER_BASE_URL`` when the arguments are not given."""
    hardening = kwargs.pop("hardening", "")
    prompt_variant = kwargs.pop("prompt_variant", "anchored")
    if kind == "none":
        return NoOpReranker()
    if kind == "api":
        model_name = model_name or os.environ.get("RERANKER_MODEL")
        base_url = base_url or os.environ.get("RERANKER_BASE_URL")
        if not model_name or not base_url:
            raise ValueError("--reranker api needs --model and --base-url "
                             "(or RERANKER_MODEL / RERANKER_BASE_URL)")
        return APIReranker(model_name, base_url, prompt_variant=prompt_variant,
                           hardening=hardening, **kwargs)
    if kind == "local":
        return LocalHFReranker(model_name or "Qwen/Qwen2.5-1.5B-Instruct",
                               prompt_variant=prompt_variant, hardening=hardening)
    raise ValueError(f"unknown reranker: {kind}")
