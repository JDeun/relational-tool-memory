"""EMMER. Audit fixed calibration trees using the full ordered RICE decision table."""

import json
import sys
from fractions import Fraction as Q
from pathlib import Path
from statistics import mean

import rtm_repair_memodaydory_rice as r

GROUPS = r.w.LAWS
PROBES = ("fresh_r", "fresh_b", "fresh_c", "swap_r", "swap_b", "swap_c")
METHODS = ("full", "fresh", "myopic", "single", "none")
CAP = 8
ROOT = (Q(1),) * len(GROUPS)
EMPTY = (0,) * len(PROBES)
FIELDS = ("hit", "call", "reverse", "score", "pairs", "probe_cost", "net", *PROBES)


def same(law, action):
    """An independent report pair has E[D D'] = rho/4 or (1-rho)/4."""
    corr = law[action % 3]
    return Q(1, 2) + Q(corr if action < 3 else 1 - corr, 8)


def leaves(tree, masses=ROOT, counts=EMPTY):
    """Each entry of masses is P(prefix | group), without the common prior."""
    if tree is None:
        yield masses, counts
        return
    if not isinstance(tree, list) or len(tree) != 3 or sum(counts) >= CAP:
        raise ValueError("malformed tree or too many probes")
    action, minus, plus = tree
    if type(action) is not int or not 0 <= action < len(PROBES):
        raise ValueError("invalid action")
    updated = tuple(n + (i == action) for i, n in enumerate(counts))
    match = tuple(p * same(g, action) for p, g in zip(masses, GROUPS, strict=True))
    differ = tuple(p - q for p, q in zip(masses, match, strict=True))
    yield from leaves(minus, differ, updated)
    yield from leaves(plus, match, updated)


def posterior(masses):
    total = sum(masses)
    return tuple(
        Q(sum(m * v for m, v in zip(masses, col, strict=True)), total)
        for col in zip(*GROUPS, strict=True)
    )


def audit(tree, questions):
    totals = [[Q(0)] * len(FIELDS) for _ in GROUPS]
    lengths = [[Q(0)] * (CAP + 1) for _ in GROUPS]
    n = 0
    for masses, counts in leaves(tree):
        n += 1
        # The same policy applies under every group at this leaf. RICE preserves
        # the original signs, action order and lexicographic answer order.
        policy = r.policy(posterior(masses))
        pairs = sum(counts)
        fee = Q(2 * pairs, 64 * questions)
        for i, (mass, law) in enumerate(zip(masses, GROUPS, strict=True)):
            hit, call, reverse, score = r.grade(law, policy)
            values = (hit, call, reverse, score, pairs, fee, score - fee, *counts)
            for j, v in enumerate(values):
                totals[i][j] += mass * v
            lengths[i][pairs] += mass
    if any(sum(row) != 1 for row in lengths):
        raise ArithmeticError("lost leaf mass")
    groups = [dict(zip(FIELDS, row, strict=True)) for row in totals]
    return {
        "leaves": n,
        "groups": groups,
        "mean": {k: mean(group[k] for group in groups) for k in FIELDS},
        "pair_count_law": lengths,
    }


def compare(left, right):
    gaps = [a["net"] - b["net"] for a, b in zip(left, right, strict=True)]
    drops = [(sum(gaps) - x) / (len(gaps) - 1) for x in gaps]
    return {
        "groups": gaps,
        "mean": mean(gaps),
        "drop": drops,
        "strict_mean": mean(gaps) > 0,
        "strict_drop": min(drops) > 0,
        "strict_groups": min(gaps) > 0,
        "losses": [i for i, v in enumerate(gaps) if v < 0],
        "losses_due_to_cost": [
            i
            for i, v in enumerate(gaps)
            if v < 0 and left[i]["score"] >= right[i]["score"]
        ],
    }


def examine(plans, questions):
    if set(plans) != set(METHODS) or plans["none"]["tree"] is not None:
        raise ValueError("unexpected policy list or baseline")
    methods = {}
    for name in METHODS:
        plan = plans[name]
        item = audit(plan["tree"], questions)
        if item["mean"]["net"] != Q(plan["net"]):
            raise ArithmeticError(f"{questions} {name} differs from the frozen value")
        methods[name] = item
    rows = {k: v["groups"] for k, v in methods.items()}
    return {
        "methods": methods,
        "full_margin": {
            k: compare(rows["full"], v) for k, v in rows.items() if k != "full"
        },
        "vs_none": {
            k: compare(v, rows["none"]) for k, v in rows.items() if k != "none"
        },
    }


def evaluate(data):
    if set(data["plans"]) != {"100", "1000", "10000", "100000"}:
        raise ValueError("unexpected question horizons")
    return {
        "experiment": "EMMER",
        "groups": GROUPS,
        "fields": {
            "groups": "zero-based order of (rho_r,rho_b,rho_c), equal prior",
            "hit": "joint X,Y,XY accuracy",
            "call": "downstream call probability",
            "reverse": "downstream reversed call probability",
            "score": "hit - call/64 before calibration fee",
            "pairs": "expected number of calibration pairs",
            "probe_cost": "2*pairs/(64*questions)",
            "net": "score - probe_cost per downstream question",
            "pair_count_law": "P(length = 0,...,8 | group)",
            "probe_fields": PROBES,
            "probe_units": "expected pairs of this type",
            "drop": "net margin after omitting each group without refitting",
            "losses_due_to_cost": "negative net margin despite nonnegative score margin",
        },
        "plans": {k: examine(v, int(k)) for k, v in data["plans"].items()},
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            default=str,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
