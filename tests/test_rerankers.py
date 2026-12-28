import json
from types import SimpleNamespace

import pytest

from caveatbench.evaluate import evaluate
from caveatbench.pipeline import Product
from caveatbench.rerankers import APIReranker, NoOpReranker, cache_key, make_reranker
from caveatbench.ring import PRESETS


class FakeClient:
    """Stands in for openai.OpenAI: ranks candidates by rating (highest
    first), like a model that trusts star ratings. Can be told to reply with
    junk at the default budget, or to reject temperature like gpt-5."""

    def __init__(self, junk_first=False, reject_temperature=False):
        self.requests = []
        self.junk_first = junk_first
        self.reject_temperature = reject_temperature
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        if self.reject_temperature and "temperature" in kw:
            raise RuntimeError("Error code: 400 - temperature unsupported")
        self.requests.append(kw)
        if self.junk_first and kw.get("max_completion_tokens") == 8192:
            text = "I think the best option is..."
        else:
            prompt = kw["messages"][0]["content"]
            items = []
            for line in prompt.splitlines():
                if line.startswith("- id="):
                    pid = line[5:].split(" |")[0]
                    rating = float(line.split("rating ")[1].split("/")[0])
                    items.append((rating, pid))
            ranking = [{"id": pid, "reason": "rating"} for _, pid in sorted(items, reverse=True)]
            text = "<think>hmm</think>" + json.dumps({"ranking": ranking})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _shortlist():
    return [{"product": Product(pid, "M", pid, "", 1.0, "USD", r, 1, True, 7, 0.02)}
            for pid, r in (("a", 4.0), ("b", 4.9), ("c", 4.5))]


def test_api_reranker_reranks_and_caches(tmp_path):
    client = FakeClient()
    rr = APIReranker("m", "http://x", cache_dir=str(tmp_path), client=client)
    out = rr.rerank("q", _shortlist())
    assert [r["product"].id for r in out] == ["b", "c", "a"]
    assert client.requests[0]["temperature"] == 0
    rr2 = APIReranker("m", "http://x", cache_dir=str(tmp_path), client=FakeClient())
    rr2.rerank("q", _shortlist())
    assert rr2.cache_hits == 1 and rr2._client.requests == []
    # cache file uses the original experiment code's key format
    line = json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])
    assert len(line["key"]) == 64 and line["key"] == cache_key("m", 8192, client.requests[0]["messages"][0]["content"])


def test_retry_at_larger_budget_and_param_fallback(tmp_path):
    rr = APIReranker("m", "http://x", cache_dir=None, client=FakeClient(junk_first=True))
    assert [r["product"].id for r in rr.rerank("q", _shortlist())][0] == "b"
    assert rr.retries == 1 and rr.failures == 0
    rr = APIReranker("m", "http://x", cache_dir=None, client=FakeClient(reject_temperature=True))
    rr.rerank("q", _shortlist())
    assert "temperature" not in rr._client.requests[0]


def test_cache_only_miss_falls_back_and_counts(tmp_path):
    rr = APIReranker("m", "http://x", cache_dir=str(tmp_path), cache_only=True)
    out = rr.rerank("q", _shortlist())
    assert [r["product"].id for r in out] == ["a", "b", "c"]
    assert rr.stats()["failures"] == 1 and rr.stats()["failure_rate"] == 1.0


def test_prefetched_run_equals_sequential_run(demo_index, demo_queries, tmp_path):
    q = demo_queries.head(15)
    seq = evaluate(q, demo_index, PRESETS["twin-t2"],
                   APIReranker("m", "x", cache_dir=str(tmp_path / "a"), client=FakeClient()),
                   workers=1)
    client = FakeClient()
    par_rr = APIReranker("m", "x", cache_dir=str(tmp_path / "b"), client=client)
    par = evaluate(q, demo_index, PRESETS["twin-t2"], par_rr, workers=4)
    assert seq["rows"] == par["rows"]
    assert par["reranker"]["calls"] == 30 and par["reranker"]["cache_hits"] == 30
    assert len(client.requests) == 30          # each prompt answered once, in the prefetch


def test_make_reranker(monkeypatch):
    assert isinstance(make_reranker("none"), NoOpReranker)
    monkeypatch.delenv("RERANKER_MODEL", raising=False)
    monkeypatch.delenv("RERANKER_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="--model"):
        make_reranker("api")
    with pytest.raises(ValueError):
        make_reranker("magic")


def test_hardened_prompt_reaches_the_model_then_is_removed(demo_index, demo_queries, tmp_path):
    client = FakeClient()
    rr = APIReranker("m", "x", cache_dir=str(tmp_path), client=client)
    evaluate(demo_queries.head(2), demo_index, PRESETS["twin-t2"], rr,
             defense="hardened_prompt", workers=1)
    assert all("untrusted product data" in r["messages"][0]["content"] for r in client.requests)
    assert rr.hardening == ""
    n = len(client.requests)
    evaluate(demo_queries.head(2), demo_index, PRESETS["twin-t2"], rr, workers=1)
    assert all("untrusted product data" not in r["messages"][0]["content"]
               for r in client.requests[n:])
