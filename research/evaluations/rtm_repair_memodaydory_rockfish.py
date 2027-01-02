"""ROCKFISH. Distinguish cross-condition transfer from diagnostic reliability."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import isqrt

SIGNS = (-1, 1)
COST = Q(1, 8)
ACTIONS = ("stop", "repeat_A", "check_B")
INDEPENDENT = ((Q(1), Q(1, 2)), (Q(4, 9), Q(3, 4)))
# Same pair law as above. A single fresh noise sign is now shared by all
# diagnoses within a tool, independently across tools. Repeating A cannot help.
SHARED = ((Q(1, 4), Q(1, 4)), (Q(1, 4), Q(3, 4)))


def key(word):
    return "".join("+" if x == 1 else "-" for x in word)


def moments(rho, r, shared=False):
    """Observable correlations of A with B and A with its repeat."""
    if abs(rho) > 1 or abs(r) > 1:
        raise ValueError("invalid sign correlation")
    return (rho, Q(1)) if shared else (rho * r * r, r * r)


def observable(ab, aa):
    # Simultaneous reversal of the latent signs kills all odd moments.
    pair = {(x, y): (1 + ab * x * y) / 4 for x, y in product(SIGNS, repeat=2)}
    triple = {
        (x, y, z): (1 + ab * y * (x + z) + aa * x * z) / 8
        for x, y, z in product(SIGNS, repeat=3)
    }
    if min(triple.values()) < 0:
        raise ValueError("incompatible correlations")
    return pair, triple


def identify(triple):
    """Population identification assuming independent, identically noisy probes."""
    aa = sum(x * z * p for (x, _, z), p in triple.items())
    ab = sum(x * y * p for (x, y, _), p in triple.items())
    if aa == 0:
        if ab != 0:
            raise ValueError("nonzero cross moment with zero reliability")
        return None, Q()
    if aa < 0 or abs(ab) > aa:
        raise ValueError("not an independent-noise model")
    r = Q(isqrt(aa.numerator), isqrt(aa.denominator))
    if r * r != aa:
        raise ValueError("root outside rational domain")
    return ab / aa, r


def hidden(rho, r, shared=False):
    """Expand the complete finite law over true signs and diagnostic errors.

    The true target B is used for scoring only. Marginalize unpurchased reports
    before choosing an answer. Each tool draws a fresh pair of true signs.
    """
    out = defaultdict(Q)
    for a, b in product(SIGNS, repeat=2):
        prior = (1 + rho * a * b) / 4
        for noises in product(SIGNS, repeat=1 if shared else 3):
            weight = prior
            for e in noises:
                weight *= Q(1 + e * r, 2)
            first, other, repeat = noises * 3 if shared else noises
            out[a * first, b * other, a * repeat, b] += weight
    if sum(out.values()) != 1:
        raise ArithmeticError("joint mass")
    return out


def marginal(law, length):
    result = dict.fromkeys(product(SIGNS, repeat=length), Q())
    for outcome, p in law.items():
        result[outcome[:length]] += p
    return result


def by_paths(law, x, action):
    """Conditional success using only the selected branch after seeing x."""
    slot = {"stop": None, "repeat_A": 2, "check_B": 1}[action]
    branches = (None,) if slot is None else SIGNS
    mass = defaultdict(Q)
    for outcome, p in law.items():
        if outcome[0] == x:
            observed = None if slot is None else outcome[slot]
            mass[observed, outcome[-1]] += p
    normalizer = sum(mass.values())
    if normalizer != Q(1, 2):
        raise ArithmeticError("initial report probability")
    successes = Q()
    report = {}
    for z in branches:
        pos, neg = mass[z, 1], mass[z, -1]
        if pos + neg == 0:
            continue
        successes += max(pos, neg)
        # Direction 0 indicates an exact tie. Either sign earns 1/2.
        report[str(z) if z is not None else "none"] = {
            "probability": (pos + neg) / normalizer,
            "positive_B": pos / (pos + neg),
            "decision": int(pos > neg) - int(pos < neg),
        }
    return successes / normalizer, report


def by_moments(rho, r, shared, x, action):
    # With x already known, the optional report z has unnormalized signed
    # target mass (rho*r*x + gamma*z)/2. The reliability gamma depends on
    # the requested condition. No unobserved response enters a decision.
    if action == "stop":
        return (1 + abs(rho * r * x)) / 2, {"none": (Q(1), (1 + rho * r * x) / 2)}
    ab, aa = moments(rho, r, shared)
    corr, gamma = {"repeat_A": (aa, rho * r), "check_B": (ab, r)}[action]
    report = {}
    value = Q()
    for z in SIGNS:
        p = (1 + corr * x * z) / 2
        delta = (rho * r * x + gamma * z) / 2
        if abs(delta) > p:
            raise ArithmeticError("bad signed mass")
        if p:
            report[str(z)] = (p, (p + delta) / (2 * p))
        value += (p + abs(delta)) / 2
    return value, report


def evaluate(rho, r, shared=False):
    ab, aa = moments(rho, r, shared)
    pair, triple = observable(ab, aa)
    law = hidden(rho, r, shared)
    if marginal(law, 2) != pair or marginal(law, 3) != triple:
        raise ArithmeticError("observable laws")
    fit = identify(triple) if not shared else None
    if not shared and r and fit != (rho, abs(r)):
        raise ArithmeticError("independent inversion")
    results = {}
    for x in SIGNS:
        rows = {}
        for action in ACTIONS:
            hits, replies = by_paths(law, x, action)
            predicted, report = by_moments(rho, r, shared, x, action)
            actual = {
                z: (v["probability"], v["positive_B"]) for z, v in replies.items()
            }
            if predicted != hits or actual != report:
                raise ArithmeticError("path/conditional mismatch")
            expense = COST * int(action != "stop")
            rows[action] = {
                "hits": hits,
                "extra_cost": expense,
                "net": hits - expense,
                "net_including_first_A": hits - expense - COST,
                "branches": replies,
            }
        best = max(v["net"] for v in rows.values())
        results[str(x)] = {
            "actions": rows,
            "best": [a for a, v in rows.items() if v["net"] == best],
            "value": best,
        }
    if results["1"]["best"] != results["-1"]["best"]:
        raise ArithmeticError("asymmetry")
    return {
        "rho": rho,
        "r": r,
        "shared": shared,
        "ab": ab,
        "aa": aa,
        "pair": {key(k): p for k, p in pair.items()},
        "triple": {key(k): p for k, p in triple.items()},
        "identified_under_independence": fit,
        "after_A": results,
    }


def study():
    independent = [evaluate(rho, r) for rho, r in INDEPENDENT]
    shared = [evaluate(rho, r, True) for rho, r in SHARED]
    rows = independent + shared
    equal_pairs = all(v["pair"] == rows[0]["pair"] for v in rows)
    separate = independent[0]["triple"] != independent[1]["triple"]
    same = shared[0]["triple"] == shared[1]["triple"]
    if not (equal_pairs and separate and same):
        raise ArithmeticError("identification witnesses")
    return {
        "cost": COST,
        "order": "A,B,A",
        "independent": independent,
        "shared": shared,
        "all_pairs_equal": equal_pairs,
        "independent_triples_distinct": separate,
        "shared_triples_equal": same,
        "path_comparisons": len(rows) * len(SIGNS) * len(ACTIONS),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
