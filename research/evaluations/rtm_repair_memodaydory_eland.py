"""ELAND. Integrate frozen plans over fresh, copied, and sign-adjusted responses."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

SIGNS = (-1, 1)
ENVIRONMENTS = tuple(
    (Q(s * r, 8), Q(b, 8), Q(h, 4))
    for s, (r, b), h in product(SIGNS, ((7, 2), (2, 7)), (0, 3))
)
ACTIONS = {"single": "X", "same": "XY", "opposite": "XZ", "free": "XYZ"}
COSTS = ("0", "1", "4")
UNIT = 128
LIMIT = 8
LAWS = ("nominal", "adjusted")


def leaves(node, allowed, events=(), depth=0):
    """For a second check count the pair jointly, without double-counting X."""
    if type(node) is int and node in (-1, 0, 1):
        yield events, node
        return
    if depth >= LIMIT or not isinstance(node, list) or len(node) != 3:
        raise ValueError("invalid decision tree")
    arm = node[0]
    if arm not in tuple(allowed):
        raise ValueError("unavailable measurement")
    if arm != "X" and (not events or events[-1][0] != "X"):
        raise ValueError("only one immediate recheck is allowed")
    for y, branch in zip(SIGNS, node[1:], strict=True):
        if arm == "X":
            nxt = (*events, (arm, y))
        else:
            nxt = (*events[:-1], (arm, events[-1][1], y))
        yield from leaves(branch, allowed, nxt, depth + 1)


def distribution(r, b, h, law):
    """Marginalize true labels, errors and the hidden copy before policy replay."""
    if law not in LAWS:
        raise ValueError("unknown response law")
    mass = {("X", x): Q(0) for x in SIGNS}
    mass.update({k: Q(0) for k in product("YZ", SIGNS, SIGNS)})
    for t, e, f, f2 in product(SIGNS, repeat=4):
        weight = (1 + r * e) * (1 + b * f) * (1 + b * f2) / Q(16)
        candidate = t * e
        original = t * f
        x = candidate * original
        mass["X", x] += weight
        for arm, m in (("Y", 1), ("Z", -1)):
            fresh = m * t * f2
            copy = m * original if law == "adjusted" else original
            mass[arm, x, m * candidate * fresh] += weight * (1 - h)
            mass[arm, x, m * candidate * copy] += weight * h
    units = {}
    for key, p in mass.items():
        scaled = p * UNIT ** (len(key) - 1)
        if scaled.denominator != 1 or scaled < 0:
            raise ArithmeticError("unsupported event probability")
        units[key] = int(scaled)
    for arm, x in product("YZ", SIGNS):
        if sum(units[arm, x, y] for y in SIGNS) != UNIT * units["X", x]:
            raise ArithmeticError("noncausal recheck")
    return units


def replay(paths, table, r, fee):
    votes = {s: 0 for s in (-1, 0, 1)}
    fresh = same = opposite = 0
    for events, decision in paths:
        x = len(events)
        y = sum(k[0] == "Y" for k in events)
        z = sum(k[0] == "Z" for k in events)
        units = prod(table[k] for k in events) * UNIT ** (LIMIT - x - y - z)
        votes[decision] += units
        fresh += x * units
        same += y * units
        opposite += z * units
    total = sum(votes.values())
    if total != UNIT**LIMIT:
        raise ArithmeticError("invalid total probability")
    reads = Q(fresh + same + opposite, total)
    hit = (
        Q(11, 16) * votes[0] + (1 + r) * votes[1] / 2 + (1 - r) * votes[-1] / 2
    ) / total
    return {
        "hit": hit,
        "net": hit - fee * reads,
        "reads": reads,
        "fresh": Q(fresh, total),
        "same": Q(same, total),
        "opposite": Q(opposite, total),
        "fallback": Q(votes[0], total),
        "trust": Q(votes[1], total),
        "reverse": Q(votes[-1], total),
    }


def summarize(paths, tables, fee):
    rows = [
        replay(paths, w, r, fee)
        for (r, _, _), w in zip(ENVIRONMENTS, tables, strict=True)
    ]
    return {
        "mean": {k: sum(row[k] for row in rows) / len(rows) for k in rows[0]},
        "by_env": rows,
        "leaves": len(paths),
        "below_none": [i for i, row in enumerate(rows) if row["net"] < Q(11, 16)],
    }


def compare(left, right):
    gaps = [
        a["net"] - b["net"]
        for a, b in zip(left["by_env"], right["by_env"], strict=True)
    ]
    total = sum(gaps)
    drop = [(total - x) / (len(gaps) - 1) for x in gaps]
    return {
        "mean": total / len(gaps),
        "min_drop": min(drop),
        "drop": drop,
        "by_env": gaps,
        "losses": [i for i, g in enumerate(gaps) if g < 0],
    }


def classes(tables, arm):
    groups = {}
    for i, w in enumerate(tables):
        sig = tuple(w[arm, x, y] for x, y in product(SIGNS, repeat=2))
        groups.setdefault(sig, []).append(i)
    return list(groups.values())


def evaluate(oryx):
    laws = {}
    margins = {}
    grouped = {}
    for law in LAWS:
        tables = [distribution(r, b, h, law) for r, b, h in ENVIRONMENTS]
        grouped[law] = {arm: classes(tables, arm) for arm in "YZ"}
        laws[law] = {}
        margins[law] = {}
        for key in COSTS:
            scores = {}
            for name, allowed in ACTIONS.items():
                plan = oryx["plans"][key][name]
                paths = list(leaves(plan["tree"], allowed))
                row = summarize(paths, tables, Q(int(key), 2048))
                if law == "nominal" and row["mean"]["net"] != Q(plan["net"]):
                    raise ArithmeticError(f"nominal mismatch for {key} {name}")
                scores[name] = row
            laws[law][key] = scores
            gaps = {
                name: compare(scores["free"], row)
                for name, row in scores.items()
                if name != "free"
            }
            gaps["opposite_minus_same"] = compare(scores["opposite"], scores["same"])
            margins[law][key] = gaps
    return {
        "environments": ENVIRONMENTS,
        "laws": laws,
        "margins": margins,
        "classes": grouped,
    }


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":"), default=str))
