"""RIVULUS. New environments with the unchanged joint-learning intervention."""

import json
from fractions import Fraction
from math import comb

import rtm_repair_memodaydory_louvar as l
import torch

TARGETS = ("independent", "stop", "tool")


def sign_test(gaps):
    wins = sum(g > 0 for g in gaps)
    losses = sum(g < 0 for g in gaps)
    count = wins + losses
    prob = min(
        Fraction(1),
        Fraction(
            2 * sum(comb(count, j) for j in range(min(wins, losses) + 1)), 2**count
        ),
    )
    return {
        "wins": wins,
        "losses": losses,
        "ties": len(gaps) - count,
        "two_sided": str(prob),
    }


def compare(rows, summary):
    comparisons = {}
    for k, s in summary.items():
        gaps = [
            v["metrics"]["joint"]["all"]["net64"] - v["metrics"][k]["all"]["net64"]
            for v in rows
        ]
        if (
            sum(gaps) != summary["joint"]["net64"] - s["net64"]
            or sum(gaps) - max(gaps) != s["net64_loo"]
        ):
            raise ArithmeticError("paired net")
        comparisons[k] = {
            **sign_test(gaps),
            "gap64": sum(gaps),
            "passes": min(
                summary["joint"]["hit"] - s["hit"],
                s["hit_loo"],
                sum(gaps),
                s["net64_loo"],
            )
            > 0,
        }
    return comparisons


def report():
    envs = l.schedule(2808001) + l.schedule(2809001)
    rows = [l.study(env) for env in envs]
    groups = {g: l.combine(rows, g) for g in rows[0]["metrics"]["joint"]}
    comparisons = compare(rows, groups["all"])
    return {
        "rows": rows,
        "groups": groups,
        "paired": comparisons,
        "relation_passed": all(comparisons[k]["passes"] for k in TARGETS),
        "all_passed": all(v["passes"] for k, v in comparisons.items() if k != "joint"),
        "note": "Net in units of 1/64. Two-sided sign tests omit tied environments, are exploratory and are not adjusted for multiple comparisons. Positive gaps favor the joint residual.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
