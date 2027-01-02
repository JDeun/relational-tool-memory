"""NYALA. Integrate fixed KUDU decision trees under hidden copying."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

SIGNS = (-1, 1)
ENVIRONMENTS = tuple((Q(r, 4), Q(b, 4)) for r, b in product((-3, -1, 1, 3), (1, 3)))
COPY = (Q(0), Q(1, 2), Q(1))
COSTS = ("0", "1", "4", "16")
METHODS = ("free", "single", "pairs", "fixed", "one", "none")
LIMIT = 8
UNIT = 64


def leaves(node, events=(), depth=0):
    """Group each observed pair into one event. Only the latest X can be extended."""
    if type(node) is int and node in (-1, 0, 1):
        yield events, node
        return
    if depth >= LIMIT or not isinstance(node, list) or len(node) != 3:
        raise ValueError("invalid or over-budget plan")
    arm = node[0]
    if arm not in ("X", "Y"):
        raise ValueError("unknown measurement")
    if arm == "Y" and (not events or len(events[-1]) != 1):
        raise ValueError("Y needs a fresh X")
    for sign, child in zip(SIGNS, node[1:], strict=True):
        if arm == "X":
            nxt = (*events, (sign,))
        else:
            nxt = (*events[:-1], (*events[-1], sign))
        yield from leaves(child, nxt, depth + 1)


def numerators(r, b, h):
    """Count all candidate and reference errors before marginalizing the copy flag."""
    masses = {key: Q(0) for n in (1, 2) for key in product(SIGNS, repeat=n)}
    for e, f, g in product(SIGNS, repeat=3):
        weight = (1 + r * e) * (1 + b * f) * (1 + b * g) / Q(8)
        x, y = e * f, e * g
        masses[(x,)] += weight
        masses[x, y] += (1 - h) * weight
        masses[x, x] += h * weight

    out = {}
    for event, mass in masses.items():
        units = mass * UNIT ** len(event)
        if units.denominator != 1 or units < 0:
            raise ArithmeticError("unsupported observation mass")
        out[event] = int(units)
    return out


def integrate(paths, weights, r, fee):
    """A leaf's event masses already include the chance of each earlier X."""
    total = fresh = checks = 0
    masses = {0: 0, 1: 0, -1: 0}
    for events, decision in paths:
        n = len(events)
        k = sum(len(pair) == 2 for pair in events)
        units = prod(weights[pair] for pair in events) * UNIT ** (LIMIT - n - k)
        total += units
        fresh += units * n
        checks += units * k
        masses[decision] += units
    if total != UNIT**LIMIT:
        raise ArithmeticError("incomplete tree mass")
    hit = (
        Q(3, 4) * masses[0] + (1 + r) * masses[1] / 2 + (1 - r) * masses[-1] / 2
    ) / total
    reads = Q(fresh + checks, total)
    return {
        "hit": hit,
        "net": hit - fee * reads,
        "reads": reads,
        "fresh": Q(fresh, total),
        "checks": Q(checks, total),
        "trust": Q(masses[1], total),
        "reverse": Q(masses[-1], total),
        "fallback": Q(masses[0], total),
    }


def summarize(paths, tables, fee):
    rows = [
        integrate(paths, w, r, fee)
        for (r, _), w in zip(ENVIRONMENTS, tables, strict=True)
    ]
    mean = {k: sum(row[k] for row in rows) / len(rows) for k in rows[0]}
    return {
        "mean": mean,
        "by_env": rows,
        "leaves": len(paths),
        "below_none": [i for i, row in enumerate(rows) if row["net"] < Q(3, 4)],
    }


def compare(left, right):
    gaps = [
        a["net"] - b["net"]
        for a, b in zip(left["by_env"], right["by_env"], strict=True)
    ]
    full = sum(gaps)
    dropped = [(full - g) / (len(gaps) - 1) for g in gaps]
    return {
        "mean": full / len(gaps),
        "min_drop": min(dropped),
        "drop": dropped,
        "losses": [i for i, g in enumerate(gaps) if g < 0],
    }


def evaluate(kudu):
    laws = {}
    margins = {}
    for h in COPY:
        tables = [numerators(r, b, h) for r, b in ENVIRONMENTS]
        summaries = laws[str(h)] = {}
        comparisons = margins[str(h)] = {}
        for cost in COSTS:
            plans = kudu["plans"][cost]
            fee = Q(int(cost), 2048)
            scores = summaries[cost] = {}
            for name in METHODS:
                paths = list(leaves(plans[name]["tree"]))
                row = summarize(paths, tables, fee)
                if not h and row["mean"]["net"] != Q(plans[name]["net"]):
                    raise ArithmeticError(f"nominal mismatch for {cost} {name}")
                scores[name] = row
            comparisons[cost] = {
                name: compare(scores["free"], scores[name]) for name in METHODS[1:]
            }
    return {"environments": ENVIRONMENTS, "laws": laws, "margins": margins}


if __name__ == "__main__":
    result = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result, sort_keys=True, default=str, separators=(",", ":")))
