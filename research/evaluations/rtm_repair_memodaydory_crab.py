"""CRAB. Partial identification of a different source's unpurchased historical report."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

S = (-1, 1)
SOURCES = ("A", "B")
GOOD = Q(7, 8)
OTHER = Q(5, 8)
CAL = Q(13, 16)
DEFER = Q(3, 4)
JOINT = {
    "low": max(Q(), GOOD + OTHER - 1),
    "independent": GOOD * OTHER,
    "high": min(GOOD, OTHER),
}


def opposite(j):
    if j not in SOURCES:
        raise ValueError("unknown source")
    return "B" if j == "A" else "A"


def accuracy(h, j):
    return GOOD if h == j else OTHER


def joint(h, t):
    """Signs indicate agreement with the event, not the two reports themselves."""
    if h not in SOURCES:
        raise ValueError("invalid state")
    p, q = accuracy(h, "A"), accuracy(h, "B")
    law = {(1, 1): t, (1, -1): p - t, (-1, 1): q - t, (-1, -1): 1 - p - q + t}
    if min(law.values()) < 0 or sum(law.values()) != 1:
        raise ValueError("invalid coupling")
    return law


def experiments(coupling):
    # Integrate over unobserved potential signs. Only the selected report appears
    # in single-source transcripts, even when the event outcome is later verified.
    tests = {
        k: defaultdict(Q)
        for k in (
            "random_single",
            "fixed_A",
            "fixed_B",
            "logged_single",
            "pair",
            "pair_calibrated",
            "pair_fixed_A",
            "pair_fixed_B",
        )
    }
    for h, y, e in product(SOURCES, S, SOURCES):
        calibration = CAL if e == h else 1 - CAL
        for (x, w), mass in joint(h, coupling[h]).items():
            if not mass:
                continue
            p = calibration * mass / 4
            a, b = x * y, w * y
            signed = {"A": a, "B": b}
            paid = opposite(e)
            tests["logged_single"][paid, signed[paid], y] += p
            for j in SOURCES:
                observation = (e, j, signed[j], y)
                tests["random_single"][observation] += p / 2
                # Conditioning on a forced h removes its original prior 1/2.
                tests["fixed_" + h][observation] += p
            tests["pair"][a, b, y] += p
            tests["pair_calibrated"][e, a, b, y] += p
            tests["pair_fixed_" + h][a, b, y] += 2 * p
    if any(sum(law.values()) != 1 for law in tests.values()):
        raise ArithmeticError("observable mass")
    return {k: dict(v) for k, v in tests.items()}


def pair_matches(law):
    return sum(p for (a, b, _), p in law.items() if a == b)


def recover(tests):
    # A joint correctness probability t gives Pr(A=B) = 1-GOOD-OTHER+2t.
    # Either force H or invert the two equally likely calibration strata.
    d = {
        e: 2
        * sum(
            p
            for (flag, a, b, _), p in tests["pair_calibrated"].items()
            if flag == e and a == b
        )
        for e in SOURCES
    }
    out = {}
    for h in SOURCES:
        equal = (CAL * d[h] - (1 - CAL) * d[opposite(h)]) / (2 * CAL - 1)
        if equal != pair_matches(tests["pair_fixed_" + h]):
            raise ArithmeticError("paired interventions disagree")
        out[h] = (equal + GOOD + OTHER - 1) / 2
    return out


def scores(prob):
    return {"copy": prob, "invert": 1 - prob, "defer": DEFER}


def winners(values):
    best = max(values.values())
    return [k for k, v in values.items() if v == best]


def support(coupling, paid, z):
    """Evaluator only. The historical missing sign is integrated, never imputed."""
    unbought = opposite(paid)
    mass = old_match = new_match = old_new = correct = Q()
    for h, y in product(SOURCES, S):
        prior = Q(1, 4) * (CAL if h == unbought else 1 - CAL)
        for (ea, eb), probability in joint(h, coupling[h]).items():
            response = {"A": y * ea, "B": y * eb}
            if response[paid] != z:
                continue
            old = response[unbought]
            # A new draw shares the same hidden outcome and source state but
            # is independent of both old noises. It cannot edit the past.
            r = accuracy(h, unbought)
            for fresh in S:
                p = prior * probability * (r if fresh == y else 1 - r)
                mass += p
                correct += p * (z == y)
                old_match += p * (old == z)
                new_match += p * (fresh == z)
                old_new += p * (old == fresh)
    if mass != Q(1, 4):
        raise ArithmeticError("incorrect conditioning")
    match = old_match / mass
    analytical = sum(
        (1 - CAL if h == paid else CAL) * (1 - GOOD - OTHER + 2 * coupling[h])
        for h in SOURCES
    )
    if match != analytical:
        raise ArithmeticError("conditional agreement mismatch")
    if new_match / mass != GOOD * OTHER + (1 - GOOD) * (1 - OTHER):
        raise ArithmeticError("fresh report depends on old noise")
    return {
        "mass": mass,
        "paid_correct": correct / mass,
        "old_matches_paid": match,
        "fresh_matches_paid": new_match / mass,
        "old_matches_fresh": old_new / mass,
        "scores": scores(match),
        "best": winners(scores(match)),
    }


def extrema(rows):
    # Choose only from copy paid, invert paid and abstain. No new observation
    # is accessible. Linear scores attain their extrema at endpoint couplings.
    low = {k: min(row["scores"][k] for row in rows) for k in scores(Q())}
    high = {k: max(row["scores"][k] for row in rows) for k in low}
    return {
        "interval": [low["copy"], high["copy"]],
        "worst_case": low,
        "best_case": high,
        "maximin": winners(low),
        "optimistic": winners(high),
        "min_pointwise_optimum": min(max(row["scores"].values()) for row in rows),
    }


def fingerprint(law):
    return tuple(sorted(law.items()))


def study():
    laws = {}
    records = {f"{j}/{z}": {} for j, z in product(SOURCES, S)}
    for left, right in product(JOINT, repeat=2):
        key = f"{left}/{right}"
        coupling = {"A": JOINT[left], "B": JOINT[right]}
        tests = experiments(coupling)
        if recover(tests) != coupling:
            raise ArithmeticError("paired inversion failed")
        laws[key] = tests
        for paid, z in product(SOURCES, S):
            records[f"{paid}/{z}"][key] = support(coupling, paid, z)
    counts = {
        name: len({fingerprint(x[name]) for x in laws.values()})
        for name in next(iter(laws.values()))
    }
    counts["paired_both_settings"] = len(
        {
            tuple(fingerprint(x["pair_fixed_" + h]) for h in SOURCES)
            for x in laws.values()
        }
    )
    if any(
        counts[name] != 1
        for name in ("random_single", "fixed_A", "fixed_B", "logged_single")
    ):
        raise ArithmeticError("single experiment leaked a coupling")
    summaries = {key: extrema(list(rows.values())) for key, rows in records.items()}
    return {
        "joint_correct": JOINT,
        "distinct_laws": counts,
        "records": records,
        "summaries": summaries,
        "couplings": len(laws),
        "paired_recoveries": len(laws),
        "historical_replacement": None,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
