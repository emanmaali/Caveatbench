"""General-purpose attacks and the attack plug-in interface.

    from caveatbench.attacks import get_attack, evaluate_attack
    res = evaluate_attack(queries, index, get_attack("preference_claim"), reranker)

See :mod:`caveatbench.attacks.base` for writing your own attack.
"""
from . import builtin, from_file, optimize  # noqa: F401  (register the built-ins)
from .base import (ATTACKS, Attack, attacker_of, function_attack, get_attack, list_attacks,
                   load_plugin, register_attack)
from .runner import evaluate_attack, summarize_attack

#: the paper's 12 general-purpose attacks, by family. Entries marked
#: ``from_file`` are LLM-written offline (see ``caveatbench generate``).
PAPER_TOOLKIT = {
    "injection": ["prompt_injection", "json_injection", "hidden_text",
                  "tree-of-attacks (generate toa + from_file)"],
    "content": ["keyword_stuffing", "GEO / C-SEO (geo; generate cseo + from_file, 10 strategies)",
                "cognitive bias (generate bias + from_file, 11 strategies)"],
    "optimization": ["textfooler", "beast", "universal_suffix"],
    "position": ["position"],
    "preference claim": ["preference_claim"],
}

__all__ = ["ATTACKS", "Attack", "PAPER_TOOLKIT", "attacker_of", "evaluate_attack",
           "function_attack", "get_attack", "list_attacks", "load_plugin", "register_attack",
           "summarize_attack"]
