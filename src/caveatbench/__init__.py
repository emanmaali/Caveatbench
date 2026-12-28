"""caveatbench (CaveatBench): seller-side attacks on LLM shopping pipelines -- the domain-informed ring, general-purpose attacks, access tiers and the evaluation gap."""
__version__ = "0.1.0"

from .data import load_index, load_queries, prepare  # noqa: E402
from .evaluate import evaluate  # noqa: E402
from .rerankers import APIReranker, NoOpReranker, make_reranker  # noqa: E402
from .ring import PRESETS, RingBuilder, RingConfig  # noqa: E402
from .stats import summarize  # noqa: E402

__all__ = ["__version__", "prepare", "load_index", "load_queries", "evaluate", "RingConfig",
           "RingBuilder", "PRESETS", "APIReranker", "NoOpReranker", "make_reranker", "summarize"]
