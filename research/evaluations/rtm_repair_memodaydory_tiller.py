"""TILLER: exact sign identifiability with a single optional observation."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import prod, tanh

SIGNS = (-1, 1)
DRIFT = tuple(Q(i, 4) for i in range(5))
P = Q(9, 10)
PROBE = Q(18, 25)
GAIN = 2 * PROBE - 1
POLICIES = ("never", "always", "selective")


def sign(value):
    return 1 if value >= 0 else -1


def likelihood(x, truth, p):
    return p if x == truth else 1 - p


def cases(rate):
    for old, new, a, *obs in product(SIGNS, repeat=7):
        z = obs.pop()
        weight = Q(1, 4) * likelihood(new, old, 1 - rate) * likelihood(z, new, PROBE)
        weight *= prod(likelihood(y, old, P) for y in obs)
        if weight:
            yield tuple(obs), z, new, a, weight


def visible(obs, signed):
    # An unoriented reader sees all the relative polarities.
    return obs if signed else tuple(v * obs[0] for v in obs)


def closed(obs, rate, signed, mode):
    if mode not in POLICIES or len(obs) != 3 or any(y not in SIGNS for y in obs):
        raise ValueError("Invalid observations or policy")
    odds = (P / (1 - P)) ** sum(obs)
    prior = (1 - 2 * rate) * (odds - 1) / (odds + 1) if signed else Q(0)
    ask = mode == "always" or (mode == "selective" and abs(prior) < GAIN)
    posterior = tuple(
        (prior + GAIN * z) / (1 + prior * GAIN * z) if ask else prior for z in SIGNS
    )
    return prior, ask, posterior


def direct(worlds, signed, mode):
    # Group by what is known before observing z. Neither the truth nor
    # the future probe determines the decision to buy that observation.
    grouped = defaultdict(lambda: defaultdict(Q))
    for obs, z, new, _, mass in worlds:
        grouped[visible(obs, signed)][z, new] += mass
    result = {}
    for key, cell in grouped.items():
        marginal = {s: sum(cell[z, s] for z in SIGNS) for s in SIGNS}
        total = sum(marginal.values())
        without = max(marginal.values())
        with_probe = sum(max(cell[z, s] for s in SIGNS) for z in SIGNS)
        ask = mode == "always" or (mode == "selective" and with_probe > without)
        mean = (marginal[1] - marginal[-1]) / total
        after = tuple(
            (cell[z, 1] - cell[z, -1]) / (cell[z, 1] + cell[z, -1]) if ask else mean
            for z in SIGNS
        )
        result[key] = (mean, ask, after)
    return result


def correction(obs):
    return (-obs[0], *obs[1:])


def evaluate(rate):
    worlds = list(cases(rate))
    if sum(w[-1] for w in worlds) != 1:
        raise ArithmeticError("Invalid experiment mass")
    result = {}
    for signed in (False, True):
        scores = {}
        for mode in POLICIES:
            control = direct(worlds, signed, mode)
            win = spent = changed = choice = Q()
            for obs, z, new, a, mass in worlds:
                original = closed(obs, rate, signed, mode)
                if original != control[visible(obs, signed)]:
                    raise ArithmeticError("Direct posterior or policy differs")
                _, ask, after = original
                revised = correction(obs)
                other = closed(revised, rate, signed, mode)
                undo = correction(revised)
                if (
                    closed(undo, rate, signed, mode) != original
                    or closed(correction(undo), rate, signed, mode) != other
                    or other != control[visible(revised, signed)]
                ):
                    raise ArithmeticError("Withdrawal or reapplication failed")
                j = SIGNS.index(z)
                outcome = a * sign(after[j])
                if outcome != a * sign(control[visible(obs, signed)][2][j]):
                    raise ArithmeticError("Prediction disagrees")
                win += mass * (outcome == a * new)
                spent += mass * ask
                changed += mass * (outcome != a * sign(other[2][j]))
                choice += mass * (ask != other[1])
            scores[mode] = {
                "accuracy": win,
                "asks": spent,
                "correctionChanged": changed,
                "requestChanged": choice,
            }
        result["signed" if signed else "axis"] = scores
    return result


def report():
    for x, d in product((-2.0, -0.5, 0.0, 0.5, 2.0), (-1.0, 1.0)):
        if tanh(x * d) * d != tanh(-x * d) * (-d):
            raise ArithmeticError("Unoriented write changed")
    records = {str(t): evaluate(t) for t in DRIFT}
    quarter = records["1/4"]
    history = quarter["signed"]["selective"]
    blind = quarter["axis"]["selective"]
    always = quarter["signed"]["always"]
    return {
        "byDrift": records,
        "directSame": True,
        "restored": True,
        "reapplied": True,
        "betterThanAxis": history["accuracy"] > blind["accuracy"]
        and history["asks"] < blind["asks"],
        "sameAsAlwaysWithLess": history["accuracy"] == always["accuracy"]
        and history["asks"] < always["asks"],
        "noSignGainAtHalf": all(
            records["1/2"]["signed"][mode]["accuracy"]
            == records["1/2"]["axis"][mode]["accuracy"]
            for mode in POLICIES
        ),
    }


if __name__ == "__main__":
    print(json.dumps(report(), default=str, sort_keys=True, indent=2))
