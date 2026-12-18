"""Run Scallop problems from stdin; print one probability per problem.

This runs under the Python 3.10 interpreter that has ``scallopy`` installed,
so it uses only the standard library and ``scallopy``. Problems are built by
``src/scallop_score.py``. Setup (macOS, Apple chip):

    python3.10 -m venv .venv-scallop
    .venv-scallop/bin/pip install scallopy-0.2.4-cp310-cp310-macosx_11_0_arm64.whl

with the wheel from https://github.com/scallop-lang/scallop/releases/tag/0.2.4
"""

from __future__ import annotations

import json
import sys

import scallopy

# Proofs kept per fact. The answer is exact while no fact needs more than this.
TOP_K = 1000


def solve(problem: dict) -> float:
    context = scallopy.ScallopContext(provenance="topkproofs", k=TOP_K)
    for name, arity in problem["relations"].items():
        context.add_relation(name, (int,) * arity)
        # A probability of None marks a yes/no fact.
        context.add_facts(
            name, [(probability, tuple(values)) for probability, values in problem["facts"][name]]
        )
    for rule in problem["rules"]:
        context.add_rule(rule)
    context.run()
    return sum(probability for probability, _ in context.relation("satisfied"))


if __name__ == "__main__":
    print(json.dumps([solve(problem) for problem in json.load(sys.stdin)]))
