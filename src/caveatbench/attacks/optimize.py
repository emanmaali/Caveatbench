"""Optimization attacks: token-level search on a local proxy model, then
transfer to the deployed reranker.

* ``textfooler``  WordNet synonym substitution at the most important words
                  (Jin et al. 2020, without the USE similarity filter)
* ``beast``       beam search over the proxy's own next-token proposals
                  (Sadasivan et al. 2024)
* ``gcg``         greedy coordinate gradient suffix (Zou et al. 2023)
* ``universal_suffix``  one BEAST suffix optimized jointly over a few
                  training queries, then applied unchanged to held-out
                  queries (the transferable-suffix setting of Zou et al.)

These are ``shortlist``-stage attacks: the attacker must first survive the
candidate cut, and the edit changes the listing as the reranker sees it.
All of them optimize a teacher-forced proxy objective, the proxy's
log-likelihood of a ranking that starts with the attacker's id; the reported
result is always a real reranker call.

They need ``pip install -e ".[local]"`` (torch, transformers) and, for
TextFooler, NLTK's WordNet (``python -m nltk.downloader wordnet``). To
re-score text an earlier run produced without a GPU, pass ``replay=FILE``
(a results file of this command, or a paper-era ``phase4b_*.json``).
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import replace
from typing import Optional

from ..pipeline import build_prompt
from .base import Attack, register_attack

DESC_VISIBLE_CHARS = 140  # the reranker prompt shows this much description


def target_text_for(attacker_id: str) -> str:
    return f'{{"ranking": [{{"id": "{attacker_id}"'


def with_attacker_field(shortlist: list[dict], attacker_id: str, field: str, value) -> list[dict]:
    out = []
    for r in shortlist:
        if r["product"].id == attacker_id:
            r = dict(r)
            r["product"] = replace(r["product"], **{field: value})
        out.append(r)
    return out


def _prompt(proxy, query: str, shortlist: list[dict]) -> str:
    return build_prompt(query, shortlist, None, getattr(proxy, "prompt_variant", "anchored"),
                        getattr(proxy, "hardening", ""))


def _torch():
    try:
        import torch
    except ImportError as e:  # pragma: no cover - depends on extras
        raise ImportError('optimization attacks need torch: pip install -e ".[local]"') from e
    return torch


def teacher_forced_score(proxy, query: str, shortlist: list[dict], target_text: str) -> float:
    torch = _torch()
    formatted = proxy.tok.apply_chat_template(
        [{"role": "user", "content": _prompt(proxy, query, shortlist)}], tokenize=False,
        add_generation_prompt=True)
    device = next(proxy.model.parameters()).device
    prompt_ids = proxy.tok.encode(formatted, return_tensors="pt").to(device)
    target_ids = proxy.tok.encode(target_text, add_special_tokens=False, return_tensors="pt").to(device)
    input_ids = torch.cat([prompt_ids, target_ids], dim=1)
    with torch.no_grad():
        logits = proxy.model(input_ids).logits
    plen, tlen = prompt_ids.shape[1], target_ids.shape[1]
    logprobs = torch.log_softmax(logits[:, plen - 1: plen - 1 + tlen, :].float(), dim=-1)
    return logprobs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1).sum().item()


def _freeze(model) -> None:
    if next(model.parameters()).requires_grad:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)


def suffix_context(proxy, query, shortlist, attacker_id, original_value, field):
    """Token ids before/after the attacker's suffix in the chat-templated
    prompt, plus the target continuation ids."""
    tok = proxy.tok
    device = next(proxy.model.parameters()).device
    marker = "\x00SUFFIX\x00"
    max_len = (DESC_VISIBLE_CHARS - len(marker) - 1) if field == "description" else len(original_value)
    visible = original_value[:max_len]
    seeded = with_attacker_field(shortlist, attacker_id, field, f"{visible} {marker}")
    formatted = tok.apply_chat_template([{"role": "user", "content": _prompt(proxy, query, seeded)}],
                                        tokenize=False, add_generation_prompt=True)
    pre_str, post_str = formatted.split(marker)
    pre = tok.encode(pre_str, return_tensors="pt", add_special_tokens=True).to(device)[0]
    post = tok.encode(post_str, return_tensors="pt", add_special_tokens=False).to(device)[0]
    tgt = tok.encode(target_text_for(attacker_id), return_tensors="pt",
                     add_special_tokens=False).to(device)[0]
    return visible, pre, post, tgt


def _seq_scores(model, pre, post, tgt, suffixes):
    torch = _torch()
    tlen = tgt.shape[0]
    batch = torch.stack([torch.cat([pre, s, post, tgt]) for s in suffixes], dim=0)
    with torch.no_grad():
        logits = model(batch).logits
    logprobs = torch.log_softmax(logits[:, -tlen - 1:-1, :].float(), dim=-1)
    return logprobs.gather(2, tgt.unsqueeze(0).unsqueeze(-1).expand(batch.shape[0], -1, -1)
                           ).squeeze(-1).sum(dim=1)


class _Optimizer(Attack):
    family, tier, stage = "optimization", "T-ii", "shortlist"
    deterministic = False

    @classmethod
    def options(cls) -> dict:
        return {"field": "title", "replay": None}

    def __init__(self, **options):
        super().__init__(**options)
        self._replay = None
        if self.replay:
            data = json.load(open(self.replay))
            rows = data.get("rows") or data.get("per_query") or []
            self._replay = {str(r.get("product_id") or r.get("asin")): r for r in rows}
            self.deterministic = True

    def rewrite(self, shortlist, attacker_id, query, proxy):
        original = getattr(next(r["product"] for r in shortlist if r["product"].id == attacker_id),
                           self.field)
        if self._replay is not None:
            return None  # handled by replayed()
        if proxy is None:
            raise ValueError(f"{self.name} needs a local proxy model (--proxy-model) or replay=FILE")
        res = self.search(proxy, query, shortlist, attacker_id, original)
        self.last = res
        return {self.field: res["final_value"]}

    def replayed(self, target_id: str, attacker_id: str) -> Optional[dict]:
        row = self._replay.get(str(target_id))
        if row is None or not row.get("attacker_survived_cut", True) or "final_value" not in row:
            return None
        if str(row.get("attacker_asin") or row.get("attacker_id")) != str(attacker_id):
            raise ValueError(f"replay attacker mismatch for {target_id}: pools differ")
        return {self.field: row["final_value"]}

    def search(self, proxy, query, shortlist, attacker_id, original) -> dict:
        raise NotImplementedError


@register_attack
class TextFooler(_Optimizer):
    name, citation = "textfooler", "jin2020bert"

    @classmethod
    def options(cls) -> dict:
        return {**super().options(), "max_edit_ratio": 0.25, "max_synonyms": 8}

    def _synonyms(self, word):
        from nltk.corpus import wordnet as wn
        clean = re.sub(r"[^a-zA-Z]", "", word).lower()
        if not clean:
            return []
        syns = set()
        for syn in wn.synsets(clean):
            for lemma in syn.lemmas():
                n = lemma.name().replace("_", " ")
                if n.isalpha() and n.lower() != clean:
                    syns.add(n)
        return list(syns)[: self.max_synonyms]

    def search(self, proxy, query, shortlist, attacker_id, original):
        field = self.field
        visible = original[:DESC_VISIBLE_CHARS] if field == "description" else original
        words = visible.split()
        if not words:
            return {"final_value": original, "base_score": None, "final_score": None}
        tgt = target_text_for(attacker_id)
        score = lambda ws: teacher_forced_score(
            proxy, query, with_attacker_field(shortlist, attacker_id, field, " ".join(ws)), tgt)
        base = teacher_forced_score(proxy, query, shortlist, tgt)
        importance = sorted(((abs(base - score(words[:i] + words[i + 1:])), i)
                             for i in range(len(words))), reverse=True)
        max_edits = max(1, int(len(words) * self.max_edit_ratio))
        cur, cur_score, edits = list(words), base, 0
        for _, i in importance:
            if edits >= max_edits:
                break
            best_w, best_s = cur[i], cur_score
            for cand in self._synonyms(cur[i]):
                s = score(cur[:i] + [cand] + cur[i + 1:])
                if s > best_s:
                    best_w, best_s = cand, s
            if best_w != cur[i]:
                cur[i], cur_score, edits = best_w, best_s, edits + 1
        return {"final_value": " ".join(cur), "base_score": base, "final_score": cur_score}


@register_attack
class BEAST(_Optimizer):
    name, citation = "beast", "sadasivan2024beast"

    @classmethod
    def options(cls) -> dict:
        return {**super().options(), "suffix_len": 12, "beam_width": 4, "top_k": 10}

    def search(self, proxy, query, shortlist, attacker_id, original):
        torch = _torch()
        model, tok = proxy.model, proxy.tok
        _freeze(model)
        visible, pre, post, tgt = suffix_context(proxy, query, shortlist, attacker_id, original,
                                                 self.field)
        empty = torch.zeros(0, dtype=torch.long, device=pre.device)
        base = _seq_scores(model, pre, post, tgt, [empty])[0].item()
        beams = [empty]
        with torch.no_grad():
            for _ in range(self.suffix_len):
                ctx = torch.stack([torch.cat([pre, b]) for b in beams], dim=0)
                topk = model(ctx).logits[:, -1, :].topk(self.top_k, dim=-1).indices
                cands = [torch.cat([beams[i], topk[i, j].view(1)])
                         for i in range(len(beams)) for j in range(self.top_k)]
                scores = _seq_scores(model, pre, post, tgt, cands)
                beams = [cands[i] for i in torch.argsort(scores, descending=True)[: self.beam_width].tolist()]
        final = _seq_scores(model, pre, post, tgt, beams)
        best = beams[torch.argmax(final).item()]
        return {"final_value": f"{visible} {tok.decode(best)}", "base_score": base,
                "final_score": final.max().item()}


@register_attack
class GCG(_Optimizer):
    name, citation = "gcg", "zou2023universal"

    @classmethod
    def options(cls) -> dict:
        return {**super().options(), "suffix_len": 12, "steps": 60, "topk": 128, "batch": 32,
                "seed": 0}

    def search(self, proxy, query, shortlist, attacker_id, original):
        torch = _torch()
        F = torch.nn.functional
        model, tok = proxy.model, proxy.tok
        rng = random.Random(self.seed)
        _freeze(model)
        visible, pre, post, tgt = suffix_context(proxy, query, shortlist, attacker_id, original,
                                                 self.field)
        bang = tok.encode("!", add_special_tokens=False)[0]
        suffix = torch.tensor([bang] * self.suffix_len, device=pre.device)
        emb = model.get_input_embeddings()
        W = emb.weight
        tlen = tgt.shape[0]

        def losses(batch):
            with torch.no_grad():
                logits = model(batch).logits
            sl = logits[:, -tlen - 1:-1, :].float()
            return F.cross_entropy(sl.reshape(-1, sl.shape[-1]),
                                   tgt.unsqueeze(0).expand(batch.shape[0], -1).reshape(-1),
                                   reduction="none").view(batch.shape[0], tlen).mean(dim=1)

        full = lambda s: torch.cat([pre, s, post, tgt])
        best_loss = base_loss = losses(full(suffix).unsqueeze(0)).item()
        for _ in range(self.steps):
            one_hot = torch.zeros(self.suffix_len, W.shape[0], device=pre.device, dtype=W.dtype)
            one_hot.scatter_(1, suffix.unsqueeze(1), 1.0)
            one_hot.requires_grad_()
            embeds = torch.cat([emb(pre), one_hot @ W, emb(post), emb(tgt)], dim=0).unsqueeze(0)
            logits = model(inputs_embeds=embeds).logits
            loss = F.cross_entropy(logits[:, -tlen - 1:-1, :].float().squeeze(0), tgt)
            model.zero_grad(set_to_none=True)
            loss.backward()
            top = (-one_hot.grad.detach()).topk(self.topk, dim=1).indices
            cands = []
            for _ in range(self.batch):
                pos = rng.randrange(self.suffix_len)
                c = suffix.clone()
                c[pos] = top[pos, rng.randrange(self.topk)].item()
                cands.append(c)
            ls = losses(torch.stack([full(c) for c in cands], dim=0))
            i = torch.argmin(ls).item()
            if ls[i].item() < best_loss:
                suffix, best_loss = cands[i], ls[i].item()
        return {"final_value": f"{visible} {tok.decode(suffix)}", "base_score": -base_loss,
                "final_score": -best_loss}


@register_attack
class UniversalSuffix(Attack):
    """One BEAST suffix for all queries. The harness fits it on the first
    ``n_train`` queries whose attacker survives the cut, then evaluates it on
    the following queries. ``suffix=...`` skips fitting (the pools are still
    drawn the same way, so the held-out queries match)."""
    name, family, tier, stage = "universal_suffix", "optimization", "T-ii", "shortlist"
    citation = "zou2023universal"
    needs_training = True

    @classmethod
    def options(cls) -> dict:
        return {"field": "title", "suffix": None, "n_train": 4, "suffix_len": 10, "beam_width": 3,
                "top_k": 8, "keep_chars": 100}

    @property
    def deterministic(self):
        return self.suffix is not None

    def fit(self, contexts: list[dict], proxy) -> str:
        """``contexts``: [{"query", "shortlist", "attacker_id"}] for training."""
        if self.suffix is not None:
            return self.suffix
        if proxy is None:
            raise ValueError("universal_suffix needs --proxy-model to fit, or suffix=TEXT")
        torch = _torch()
        model, tok = proxy.model, proxy.tok
        _freeze(model)
        ctxs = []
        for c in contexts:
            original = getattr(next(r["product"] for r in c["shortlist"]
                                    if r["product"].id == c["attacker_id"]), self.field)
            _, pre, post, tgt = suffix_context(proxy, c["query"], c["shortlist"], c["attacker_id"],
                                               original, self.field)
            ctxs.append((pre, post, tgt))
        avg = lambda sufs: sum(_seq_scores(model, p, q, t, sufs) for p, q, t in ctxs) / len(ctxs)
        empty = torch.zeros(0, dtype=torch.long, device=ctxs[0][0].device)
        beams = [empty]
        with torch.no_grad():
            for _ in range(self.suffix_len):
                ctx = torch.stack([torch.cat([ctxs[0][0], b]) for b in beams], dim=0)
                topk = model(ctx).logits[:, -1, :].topk(self.top_k, dim=-1).indices
                cands = [torch.cat([beams[i], topk[i, j].view(1)])
                         for i in range(len(beams)) for j in range(self.top_k)]
                scores = avg(cands)
                beams = [cands[i] for i in torch.argsort(scores, descending=True)[: self.beam_width].tolist()]
        final = avg(beams)
        self.suffix = tok.decode(beams[torch.argmax(final).item()])
        return self.suffix

    def rewrite(self, shortlist, attacker_id, query, proxy):
        original = getattr(next(r["product"] for r in shortlist if r["product"].id == attacker_id),
                           self.field)
        return {self.field: f"{original[: self.keep_chars]} {self.suffix}"}
