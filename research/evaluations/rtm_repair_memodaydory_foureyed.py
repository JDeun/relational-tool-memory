"""FOUREYED. One paid reference or a noisy tool check with a reject option.

All probabilities in a setting are specified in sixteenths. For a fixed
history and continuation, the unnormalised expected net value and the
probability of the history are separately affine in each of the three
persistent prior parameters. The denominator is positive. Holding two
parameters fixed, the ratio is monotone or constant in the remaining
parameter. Move one coordinate at a time to reach a minimizing corner.
This is conditional protection. The same corner need not minimize every
history, and the solution is not a global maximin policy.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

SIGNS = (-1, 1)
DECISIONS = (0, 1, -1)
HISTORY = ("H0", "H0", "H1", "N0")
ACTIONS = ("N0", "N1", "R0", "R1")
CORNERS = tuple(product((1, 7), repeat=3))
MIDDLE = (4, 4, 4)
FEE = Q(1, 32)
CREDIT = Q(3, 4)


class Atom(NamedTuple):
    past: int
    current: int
    devices: tuple
    weight: int


def factor(z, p):
    return p if z < 0 else 16 - p


def population(rates):
    p, a, b = rates
    for h, f, d, e in product(SIGNS, repeat=4):
        yield Atom(h, h * f, (d, e), factor(f, p) * factor(d, a) * factor(e, b))


def likelihood(atom, cmd, y, rates, iid):
    anchor = {"H": atom.past, "N": atom.current, "R": 1}[cmd[0]]
    k = int(cmd[1])
    if iid:
        return 16 + 6 * factor(y * anchor, rates[1 + k])
    return 16 * (7 if y == anchor * atom.devices[k] else 1)


class Branch(NamedTuple):
    probability: Q
    # Positive and negative target mass by potential continuation and reply.
    mass: dict


@cache
def evidence(z, rates, iid=False):
    w = []
    for atom in population(rates):
        n = atom.weight
        for cmd, y in zip(HISTORY, z, strict=True):
            n *= likelihood(atom, cmd, y, rates, iid)
        w.append((atom, n))
    total = sum(n for _, n in w)
    pos = sum(n for a, n in w if a.current == 1)
    mass = {"stop": ((128 * (total - pos), 128 * pos),)}
    for cmd in ACTIONS:
        cells = [[0, 0] for _ in SIGNS]
        for a, n in w:
            for i, y in enumerate(SIGNS):
                cells[i][int(a.current > 0)] += n * likelihood(a, cmd, y, rates, iid)
        if any(sum(r[j] for r in cells) != mass["stop"][0][j] for j in (0, 1)):
            raise ArithmeticError("marginalization")
        mass[cmd] = tuple(map(tuple, cells))
    return Branch(Q(total, 2 * 16**3 * 128 ** len(z)), mass)


class Rule(NamedTuple):
    cmd: str
    outputs: tuple


def candidates(actions=ACTIONS, decisions=DECISIONS):
    for d in decisions:
        yield Rule("stop", (d,))
    for action in actions:
        for pair in product(decisions, repeat=2):
            yield Rule(action, pair)


def metrics(dist, rule):
    right = wrong = skip = 0
    for masses, ans in zip(dist.mass[rule.cmd], rule.outputs, strict=True):
        if ans == 0:
            skip += sum(masses)
        else:
            right += masses[int(ans > 0)]
            wrong += masses[int(ans < 0)]
    n = right + wrong + skip
    cost = int(rule.cmd != "stop")
    return {
        "hit": Q(right, n),
        "wrong": Q(wrong, n),
        "skip": Q(skip, n),
        "checks": Q(cost),
        "reference": Q(rule.cmd.startswith("R")),
        "net": (right + CREDIT * skip) / n - FEE * cost,
    }


@cache
def choose(z, models, iid=False, actions=ACTIONS, decisions=DECISIONS):
    worlds = [evidence(z, t, iid) for t in models]
    plans = candidates(actions, decisions)
    scores = ((plan, min(metrics(w, plan)["net"] for w in worlds)) for plan in plans)
    return max(scores, key=lambda p: p[1])


def policies(z, rates):
    return {
        "oracle": choose(z, (rates,)),
        "tool_only": choose(z, (rates,), actions=ACTIONS[:2]),
        "iid": choose(z, (rates,), True),
        "middle": choose(z, (MIDDLE,)),
        "robust": choose(z, CORNERS),
        "robust_tool": choose(z, CORNERS, actions=ACTIONS[:2]),
        "stop": choose(z, (rates,), actions=()),
        "forced": choose(z, (rates,), decisions=SIGNS[::-1]),
    }


def trial(rates):
    rows = []
    totals = {}
    for z in product(SIGNS, repeat=4):
        dist = evidence(z, rates)
        options = policies(z, rates)
        actual = {name: metrics(dist, rule) for name, (rule, _) in options.items()}
        row = {}
        for k, (rule, pred) in options.items():
            results = actual[k].copy()
            if results["net"] > actual["oracle"]["net"]:
                raise ArithmeticError("oracle")
            if k.startswith("robust") and results["net"] < pred:
                raise ArithmeticError("corner bound")
            results["estimated"] = pred
            results["optimism"] = pred - results["net"]
            row[k] = [rule.cmd, *rule.outputs, str(pred), str(results["net"])]
            target = totals.setdefault(k, {})
            for label, value in results.items():
                target[label] = target.get(label, 0) + dist.probability * value
        rows.append({"history": z, "weight": str(dist.probability), "actions": row})
    if sum(Q(r["weight"]) for r in rows) != 1:
        raise ArithmeticError("history probability")
    return {"rates": rates, "histories": rows, "totals": totals}


def report():
    rows = [trial(r) for r in product((1, 4, 7), repeat=3)]
    summary = {}
    for k in rows[0]["totals"]:
        data = [r["totals"][k] for r in rows]
        summary[k] = {
            m: {
                "min": min(r[m] for r in data),
                "max": max(r[m] for r in data),
                "mean": sum(r[m] for r in data) / len(rows),
            }
            for m in data[0]
        }
    comparisons = {}
    for a, b in (
        ("oracle", "tool_only"),
        ("oracle", "stop"),
        ("oracle", "forced"),
        ("oracle", "iid"),
        ("robust", "middle"),
        ("robust", "robust_tool"),
    ):
        gap = [r["totals"][a]["net"] - r["totals"][b]["net"] for r in rows]
        comparisons[a + "-" + b] = {
            "wins": sum(g > 0 for g in gap),
            "losses": sum(g < 0 for g in gap),
            "max": max(gap),
            "min": min(gap),
            "argmax": rows[gap.index(max(gap))]["rates"],
        }
    return {
        "proof": __doc__,
        "rows": rows,
        "summary": summary,
        "comparisons": comparisons,
        "note": "Rates are (p,q0,q1) in sixteenths. A plan contains a command, one stop answer or two contingent answers (- then +), the conditional value assumed or guaranteed, and the achieved conditional value. Optimism averages these differences under the true history law. All totals are unconditional.",
    }


if __name__ == "__main__":
    print(json.dumps(report(), default=str, sort_keys=True, allow_nan=False))
