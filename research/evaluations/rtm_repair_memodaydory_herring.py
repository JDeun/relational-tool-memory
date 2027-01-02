"""HERRING. One optional observation after an uncertain command.

The reward is a single joint hit on the cause and its direction. The first
two readings are common to all arms. Only the optional action is charged.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

SIGNS = (1, -1)
STATES = tuple(product(("X", "U"), SIGNS))
HISTORIES = tuple(product(SIGNS, repeat=2))
GRID = (Q(1, 2), Q(5, 8), Q(3, 4), Q(7, 8), Q(1))
STOP, READ, METER, NEW = "stop", "reread", "meter_X", "recommand"
ACTIONS = (STOP, READ, METER, NEW)
FEES = {STOP: Q(), READ: Q(1, 64), METER: Q(1, 32), NEW: Q(1, 16)}
METER_ACCURACY = Q(15, 16)


def draw(p):
    return ((1, p), (-1, 1 - p))


def paths(q, r, action):
    """Joint masses for two reports, optional receipt and true (cause,h).

    A successful command changes X only. A reread resamples sensor noise
    without resetting X. A new request acts on an independent reset to +1.
    """
    law = defaultdict(Q)
    executions = ((-1, q), (1, 1 - q))
    resets = executions if action == NEW else ((1, Q(1)),)
    noise = {
        STOP: ((0, Q(1)),),
        READ: draw(r),
        METER: draw(METER_ACCURACY),
        NEW: draw(r),
    }[action]
    for (cause, h), (x, p), (next_x, w) in product(STATES, executions, resets):
        y = h * x if cause == "X" else h
        new_y = h * next_x if cause == "X" else h
        signal = {STOP: 0, READ: y, METER: x, NEW: new_y}[action]
        for (e, a), (f, b), (g, c) in product(draw(r), draw(r), noise):
            law[h * e, y * f, signal * g, cause, h] += p * w * a * b * c / 4
    return law


def moments(q, r, action, u, v, z, cause, h):
    """Independent calculation using the first two moments of binary reports."""
    d = 1 - 2 * q
    k = 2 * r - 1
    m = d if cause == "X" else Q(1)
    initial = (1 + u * k * h) / 2
    second = k * h * m
    if action == STOP:
        return initial * (1 + v * second) / 8
    if action == METER:
        t = 2 * METER_ACCURACY - 1
        extra = t * d
        correlation = k * h * t * (1 if cause == "X" else d)
    else:
        extra = second
        correlation = k * k if action == READ else second * second
    return initial * (1 + v * second + z * extra + v * z * correlation) / 16


def checked(q, r, action):
    law = paths(q, r, action)
    if sum(law.values()) != 1:
        raise ArithmeticError("joint mass")
    for (u, v), z, (cause, h) in product(
        HISTORIES, (0,) if action == STOP else SIGNS, STATES
    ):
        if law[u, v, z, cause, h] != moments(q, r, action, u, v, z, cause, h):
            raise ArithmeticError("structural law versus binary moments")
    return law


def decision(law, history, action):
    """Choose the terminal pair only after marginalizing unobserved execution."""
    u, v = history
    mass = correct = Q()
    guesses = {}
    for z in (0,) if action == STOP else SIGNS:
        weights = {(cause, h): law[u, v, z, cause, h] for cause, h in STATES}
        receipt = sum(weights.values())
        if not receipt:
            continue
        pick = max(STATES, key=weights.get)
        guesses[str(z)] = pick
        correct += weights[pick]
        mass += receipt
    if not mass:
        raise ArithmeticError("impossible initial observations")
    return mass, correct / mass, guesses


def ranking(scores):
    def order(key):
        delta = scores[READ][key] - scores[NEW][key]
        return READ if delta > 0 else NEW if delta < 0 else "tie"

    return {"hits": order("hits"), "net": order("net")}


def best(scores):
    value = max(row["net"] for row in scores.values())
    ties = [op for op in ACTIONS if scores[op]["net"] == value]
    return ties[0], ties


def environment(q, r):
    laws = {a: checked(q, r, a) for a in ACTIONS}
    fixed = {a: {"hits": Q(), "net": Q()} for a in ACTIONS}
    purchases = dict.fromkeys(ACTIONS, Q())
    rows = {}
    adaptive_hits = adaptive_net = Q()
    for history in HISTORIES:
        key = "".join("+" if z == 1 else "-" for z in history)
        scores = {}
        expected = None
        for a in ACTIONS:
            p, hits, guesses = decision(laws[a], history, a)
            if expected is not None and p != expected:
                raise ArithmeticError("new choice changed history probability")
            expected = p
            scores[a] = {"hits": hits, "net": hits - FEES[a], "answers": guesses}
            fixed[a]["hits"] += p * hits
            fixed[a]["net"] += p * (hits - FEES[a])
        pick, ties = best(scores)
        purchases[pick] += expected
        adaptive_hits += expected * scores[pick]["hits"]
        adaptive_net += expected * scores[pick]["net"]
        rows[key] = {
            "mass": expected,
            "chosen": pick,
            "ties": ties,
            "ranking": ranking(scores),
            "actions": scores,
        }
    for a, b in (("++", "--"), ("+-", "-+")):
        if rows[a]["mass"] != rows[b]["mass"] or rows[a]["ties"] != rows[b]["ties"]:
            raise ArithmeticError("sign reversal symmetry")
        for action in ACTIONS:
            if rows[a]["actions"][action]["net"] != rows[b]["actions"][action]["net"]:
                raise ArithmeticError("conditional value symmetry")
    cost = sum(p * FEES[a] for a, p in purchases.items())
    if sum(purchases.values()) != 1 or adaptive_hits - cost != adaptive_net:
        raise ArithmeticError("adaptive accounting")
    winner, tied = best(fixed)
    gain = adaptive_net - fixed[winner]["net"]
    if gain < 0 or (gain == 0) != bool(
        set(rows["++"]["ties"]) & set(rows["+-"]["ties"])
    ):
        raise ArithmeticError("adaptation versus common optimal action")
    pair_order = {t: rows[k]["ranking"] for t, k in (("agree", "++"), ("differ", "+-"))}
    pair_order["fixed"] = ranking(fixed)
    return {
        "q": q,
        "r": r,
        "histories": rows,
        "fixed": fixed,
        "best_fixed": winner,
        "best_fixed_ties": tied,
        "adaptive": {
            "hits": adaptive_hits,
            "cost": cost,
            "net": adaptive_net,
            "actions": purchases,
        },
        "gain_over_best_fixed": gain,
        "ranking": pair_order,
    }


def study():
    rows = [environment(q, r) for q, r in product(GRID, repeat=2)]
    groups = {}
    for prefix in ("agree", "differ", "fixed"):
        groups[prefix] = {
            key: {
                preference: [
                    [row["q"], row["r"]]
                    for row in rows
                    if row["ranking"][prefix][key] == preference
                ]
                for preference in (READ, NEW, "tie")
            }
            for key in ("hits", "net")
        }
    return {
        "environments": rows,
        "strict_gain": [
            [row["q"], row["r"]] for row in rows if row["gain_over_best_fixed"] > 0
        ],
        "reread_vs_new": groups,
        "conditional_reversals": {
            key: [
                [row["q"], row["r"]]
                for row in rows
                if {row["ranking"]["agree"][key], row["ranking"]["differ"][key]}
                == {READ, NEW}
            ]
            for key in ("hits", "net")
        },
        "fees": FEES,
        "meter_accuracy": METER_ACCURACY,
        "action_order": ACTIONS,
        "terminal_tie_order": STATES,
        "history_order": ["ordinary Y", "post-request Y"],
        "fixed": "One named optional action chosen before both reports. Final guesses use all purchased evidence.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), allow_nan=False, default=str
        )
    )
