"""JERBOA. Verify a conditional reset policy by explicit latent coin branching."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

SIGNS = (-1, 1)
PAIRS = tuple(product(SIGNS, repeat=2))
BASE, FIRST, RESET = Q(3, 4), Q(1, 16384), Q(1, 1024)
HIT = {"weak": Q(5, 8), "strong": Q(7, 8)}
LOWERS = (Q(0), Q(7, 15), Q(31, 64), Q(1, 2), Q(33, 64), Q(3, 4), Q(1))
MODES = ("constant", "by_x", "by_ef")


def signs(p):
    return ((-1, 1 - p), (1, p))


def device(mode, values):
    """The coin may depend on past signs, never on the fresh draw."""
    ids = {
        "constant": (0, 0, 0, 0),
        "by_x": (1, 0, 0, 1),
        "by_ef": (0, 1, 2, 3),
    }[mode]
    if len(values) != 1 + max(ids) or any(p < 0 or p > 1 for p in values):
        raise ValueError("invalid reset probabilities")
    return tuple(values[i] for i in ids)


def distribution(world, probs):
    """Joint law of first response, reset response, and reset success."""
    p = HIT[world]
    b = HIT["strong" if world == "weak" else "weak"]
    coins = dict(zip(PAIRS, probs, strict=True))
    table = dict.fromkeys(product(SIGNS, SIGNS, (False, True)), Q(0))
    for e, pe in signs(p):
        for f, pf in signs(b):
            x = e * f
            prob = coins[e, f]
            table[x, x, False] += pe * pf * (1 - prob)
            for fresh, w in signs(b):
                table[x, e * fresh, True] += pe * pf * prob * w
    if sum(table.values()) != 1 or min(table.values()) < 0:
        raise ArithmeticError("invalid latent distribution")
    return table


def replay(world, table, stage):
    if type(stage) is not int or stage not in (0, 1, 2):
        raise ValueError("unknown policy")
    first = Q(stage > 0)
    resets = fresh = trust = Q(0)
    for (x, y, success), mass in table.items():
        if stage == 2 or (stage == 1 and x < 0):
            resets += mass
            fresh += mass * success
            trust += mass * (x != y)
    correct = HIT[world]
    fixes = trust * (1 - BASE) * correct
    losses = trust * BASE * (1 - correct)
    hit = (1 - trust) * BASE + trust * correct
    if hit - BASE != fixes - losses:
        raise ArithmeticError("new-case correction accounting")
    cost = FIRST * first + RESET * resets
    return {
        "first": first,
        "resets": resets,
        "reads": first + resets,
        "fresh": fresh,
        "copied": resets - fresh,
        "trust": trust,
        "fallback": 1 - trust,
        "fixes": fixes,
        "losses": losses,
        "hit": hit,
        "cost": cost,
        "net": hit - cost,
    }


def pair(rows):
    mean = {k: (rows["weak"][k] + rows["strong"][k]) / 2 for k in rows["weak"]}
    return {**rows, "mean": mean}


def optimum(tables):
    """At known parameters, optimize the terminal decisions and each query."""

    def choose(masses):
        fallback = BASE * sum(masses.values())
        trust = sum(HIT[w] * masses[w] for w in HIT)
        return max(fallback, trust)

    actions = {}
    ordinary = reset_allowed = Q(0)
    for x in SIGNS:
        xy = {
            y: {w: sum(tables[w][x, y, b] for b in (False, True)) / 2 for w in HIT}
            for y in SIGNS
        }
        first = {w: sum(xy[y][w] for y in SIGNS) for w in HIT}
        stop = choose(first)
        # Ordinary requests return X with certainty on the adversarial device.
        ask = sum(choose(xy[y]) for y in SIGNS) - RESET * sum(first.values())
        actions[str(x)] = "reset" if ask > stop else "stop"
        ordinary += stop
        reset_allowed += max(stop, ask)
    no_check = choose({w: Q(1, 2) for w in HIT})
    return {
        "none": no_check,
        "ordinary": max(no_check, ordinary - FIRST),
        "ordinary_forced": ordinary - FIRST,
        "upper": max(no_check, reset_allowed - FIRST),
        "after_first": actions,
    }


def endpoints(lower, mode, stage):
    """Separate minimization is exact since each world's policy payoff is affine."""
    depth = {"constant": 1, "by_x": 2, "by_ef": 4}[mode]
    choices = sorted({lower, Q(1)})
    best, params, ties = {}, {}, {}
    for w in HIT:
        candidates = {}
        for values in product(choices, repeat=depth):
            candidates[values] = replay(w, distribution(w, device(mode, values)), stage)
        worst = min(r["net"] for r in candidates.values())
        keys = [k for k, v in candidates.items() if v["net"] == worst]
        params[w], ties[w] = keys[0], len(keys)
        best[w] = candidates[keys[0]]
    return {**pair(best), "p": params, "ties": ties}


def verify(lower, plan):
    p = {w: Q(plan["p_" + w]) for w in HIT}
    if min(p.values()) < lower:
        raise ValueError("claimed device violates lower bound")
    tables = {w: distribution(w, device("constant", [p[w]])) for w in HIT}
    stage = plan["stage"]
    known = pair({w: replay(w, tables[w], stage) for w in HIT})
    bound = optimum(tables)
    fixed = {mode: endpoints(lower, mode, stage) for mode in MODES}
    force = {mode: endpoints(lower, mode, 2) for mode in MODES}
    value = fixed["constant"]["mean"]["net"]
    if not value == known["mean"]["net"] == bound["upper"] == Q(plan["value"]):
        raise ArithmeticError(f"guarantee mismatch at {lower}")
    return {
        "stage": stage,
        "value": value,
        "p": p,
        "at_device": known,
        "bounds": bound,
        "worst": fixed,
        "force2": force,
        "margins": {
            mode: {
                "none": row["mean"]["net"] - bound["none"],
                "ordinary": row["mean"]["net"] - bound["ordinary"],
                "force2": row["mean"]["net"] - force[mode]["mean"]["net"],
                "vs_nominal": row["mean"]["net"] - value,
            }
            for mode, row in fixed.items()
        },
    }


def evaluate(hare):
    return {"scores": {str(u): verify(u, hare["plans"][str(u)]) for u in LOWERS}}


if __name__ == "__main__":
    out = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(out, sort_keys=True, separators=(",", ":"), default=str))
