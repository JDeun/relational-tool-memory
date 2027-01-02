"""MANUL. Exact replay of calibration and fixed orientation-aware tool plans."""

import json
import sys
from collections import defaultdict
from fractions import Fraction as Q
from itertools import pairwise, product
from math import prod
from pathlib import Path

P = (Q(3, 4), Q(1, 2), Q(1, 4))
FEES = (Q(0), Q(1, 512), Q(1, 128))
COUNTS = (0, 1, 3, 5)
SIGNS = (-1, 1)
CONDITIONS = tuple(product((0, 1), SIGNS))
FIELDS = ("A", "B", "AB", "reads", "switches", "tests", "hit", "net")


def calibration(n, d, p):
    """Group all reference outcomes by observed margin and chosen alignment."""
    groups = defaultdict(Q)
    for tape in product(SIGNS, repeat=n):
        k = tape.count(d)
        mass = p**k * (1 - p) ** (n - k)
        vote = sum(tape)
        if vote:
            groups[abs(vote), 1 if vote > 0 else -1] += mass
        else:
            for sign in SIGNS:
                groups[0, sign] += mass / 2
    if sum(groups.values()) != 1:
        raise ArithmeticError("invalid calibration mass")
    return dict(groups)


def leaves(tree, allow, history=()):
    if not isinstance(tree, list) or not tree:
        raise ValueError("invalid policy")
    arm = tree[0]
    if arm is None:
        if len(tree) != 4 or any(
            type(x) is not int or x not in SIGNS for x in tree[1:]
        ):
            raise ValueError("invalid answers")
        yield history, tree[1:]
        return
    if (
        len(history) >= 4
        or len(tree) != 3
        or type(arm) is not int
        or arm not in range(5 if allow else 4)
    ):
        raise ValueError("invalid observation")
    for sign, child in zip(SIGNS, tree[1:], strict=True):
        yield from leaves(child, allow, (*history, (arm, sign)))


def replay(paths, z, d, align, cost):
    """Use one alignment for the entire path and score the physical reports."""
    acc = {k: 0 for k in FIELDS[:6]}
    for a, b, s in product(SIGNS, repeat=3):
        ordinary = (
            (7 * a, 5 * b - 2 * s, 6 * s, a * b + 6 * s)
            if z == 0
            else (3 * a - 4 * s, 2 * b + 5 * s, 6 * s, 7 * a * b)
        )
        raw = (*ordinary, 6 * d * (2 * z - 1))
        total = 0
        for path, ans in paths:
            mass = 16 ** (4 - len(path)) * prod(
                8 + y * raw[k] * (align if k == 4 else 1) for k, y in path
            )
            total += mass
            acc["A"] += mass * (ans[0] == a)
            acc["B"] += mass * (ans[1] == b)
            acc["AB"] += mass * (ans[2] == a * b)
            acc["reads"] += mass * len(path)
            acc["switches"] += mass * sum(
                path[j - 1][0] != path[j][0] for j in range(1, len(path))
            )
            acc["tests"] += mass * sum(k == 4 for k, _ in path)
        if total != 16**4:
            raise ArithmeticError("missing branches")
    out = {k: Q(v, 8 * 16**4) for k, v in acc.items()}
    out["hit"] = (2 * out["A"] + out["B"] + 5 * out["AB"]) / 8
    out["net"] = out["hit"] - (out["reads"] + cost * out["switches"]) / 128
    return out


def weighted(items):
    rows = tuple(items)
    if sum(w for w, _ in rows) != 1 or any(w < 0 for w, _ in rows):
        raise ValueError("invalid weights")
    return {k: sum(w * row[k] for w, row in rows) for k in FIELDS}


def component(plan, n, allow, cost):
    paths = {int(k): list(leaves(tree, allow)) for k, tree in plan["trees"].items()}
    if set(paths) != set(range(n % 2, n + 1, 2)):
        raise ValueError("missing majority margin")
    values = tuple(map(Q, plan["values"]))
    scores = {p: {} for p in P}
    for z, d in CONDITIONS:
        physical = {
            (m, align): replay(branches, z, d, align, cost)
            for m, branches in paths.items()
            for align in SIGNS
        }
        for p in P:
            scores[p][z, d] = weighted(
                (mass, physical[key]) for key, mass in calibration(n, d, p).items()
            )
        if scores[P[0]][z, d]["net"] != values[z]:
            raise ArithmeticError("wrong nominal component net")
    return scores


def audit(case, n, allow, cost):
    if case["n"] != n or case["allow"] is not allow or case["cost"] != cost:
        raise ValueError("case mismatch")
    parts = [(Q(m["weight"]), component(m, n, allow, cost)) for m in case["mix"]]
    table = {}
    for p in P:
        rows = {
            f"{z}{d:+d}": weighted((w, v[p][z, d]) for w, v in parts)
            for z, d in CONDITIONS
        }
        worst = min(row["net"] for row in rows.values())
        if p == P[0] and worst != Q(case["upper"]):
            raise ArithmeticError("wrong nominal guarantee")
        table[str(p)] = {"worst": worst, "conditions": rows}
    return table


def summarize(scores, off):
    """The nominal choice stays fixed. Best counts under other laws are diagnostics."""
    summary = {}
    for p in P:
        vals = scores[p]
        fees = {}
        for fee in FEES:
            n = max(COUNTS, key=lambda i: (vals[i] - i * fee, -i))
            ref = max(COUNTS, key=lambda i: (scores[P[0]][i] - i * fee, -i))
            best = vals[n] - n * fee
            held = vals[ref] - ref * fee
            fees[str(fee)] = {
                "n": n,
                "best": best,
                "gain": best - off[p],
                "fixed_n": ref,
                "fixed_net": held,
                "fixed_gain": held - off[p],
                "loss": scores[P[0]][ref] - vals[ref],
            }
        summary[str(p)] = {
            "off": off[p],
            "worst": vals,
            "fees": fees,
            "zero_gap": vals[0] - off[p],
            "nondecreasing": all(vals[i] <= vals[j] for i, j in pairwise(COUNTS)),
        }
    return summary


def evaluate(data):
    rows = {}
    summary = {}
    for cost in (0, 2):
        base = f"off{cost}"
        rows[base] = audit(data["cases"][base], 0, False, cost)
        scores = {p: {} for p in P}
        for n in COUNTS:
            key = f"on{cost}_{n}"
            rows[key] = audit(data["cases"][key], n, True, cost)
            for p in P:
                scores[p][n] = rows[key][str(p)]["worst"]
        summary[str(cost)] = summarize(
            scores, {p: rows[base][str(p)]["worst"] for p in P}
        )
    return {"cases": rows, "summary": summary}


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(evaluate(data), sort_keys=True, separators=(",", ":"), default=str)
    )
