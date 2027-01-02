"""TANG. Exact costs of calibration in an unknown but fixed tool population.

With only one condition per tool, its true sign is uniform in either world.
For any specific word of t responses containing k positives, its likelihood is
(p^k q^(t-k) + q^k p^(t-k))/2, q=1-p. The same likelihood in both worlds
also gives the same conditional likelihood for every next response. This
covers adaptive stopping and the choice of condition based on older tools.
"""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import comb

SIGNS = (-1, 1)
P = Q(7, 8)
R = 2 * P - 1
D = Q(3, 4)
COSTS = (Q(1, 16), Q(1, 8), Q(3, 16))
FUTURES = (1, 16, 128)
OBSERVE = {"none": (), "A": (0,), "B": (1,), "AB": (0, 1)}
POLICIES = (*OBSERVE, "choose_after_A", "free_choice")


def latent(world):
    """Enumerate +x, -x, +w, -w, followed by two independent probes."""
    weights = {1: (7, 7, 1, 1), -1: (1, 1, 7, 7)}[world]
    for (a, b), weight in zip(((1, 1), (-1, -1), (1, -1), (-1, 1)), weights):
        for u, v in product(SIGNS, repeat=2):
            prob = Q(weight, 16) * (P if u == 1 else 1 - P) * (P if v == 1 else 1 - P)
            yield (a, b), (a * u, b * v), prob


def one_condition(t, k):
    """Verify the probability of one ordered word under either condition."""
    up = P**k * (1 - P) ** (t - k)
    down = (1 - P) ** k * P ** (t - k)
    expected = (up + down) / 2
    for world, i in product(SIGNS, range(2)):
        mass = sum(p * (up if truth[i] > 0 else down) for truth, _, p in latent(world))
        if mass != expected:
            raise ArithmeticError("single-condition likelihood")
    return expected


def pair_law(world):
    law = defaultdict(Q)
    for _, reports, p in latent(world):
        law[reports] += p
    for (x, y), p in law.items():
        if p != (1 + world * D * R**2 * x * y) / 4:
            raise ArithmeticError("pair probability")
    return law


def count_laws(n):
    """Joint masses of world and agreement count via independent tool draws."""
    mass = {(w, 0): Q(1, 2) for w in SIGNS}
    pairs = {w: pair_law(w) for w in SIGNS}
    for _ in range(n):
        new = defaultdict(Q)
        for (w, k), prior in mass.items():
            for (x, y), p in pairs[w].items():
                new[w, k + (x == y)] += prior * p
        mass = new
    if sum(mass.values()) != 1:
        raise ArithmeticError("history mass")
    for k in range(n + 1):
        for w in SIGNS:
            agree = (1 + w * D * R**2) / 2
            expected = comb(n, k) * agree**k * (1 - agree) ** (n - k) / 2
            if expected != mass[w, k]:
                raise ArithmeticError("agreement count")
        yield {w: mass[w, k] for w in SIGNS}


def fresh(weights):
    """Maximize conditional hits using only the purchased reports.

    The two worlds are marginalized before choosing. The measured truth B
    contributes only to the probability of a hit. No fresh report or score
    changes the calibration used for subsequent tools.
    """
    total = sum(weights.values())
    bias = (weights[1] - weights[-1]) / total
    hits = {}
    for action, indices in OBSERVE.items():
        events = defaultdict(lambda: [Q(), Q()])
        for w in SIGNS:
            for (_, b), reports, p in latent(w):
                seen = tuple(reports[i] for i in indices)
                events[seen][int(b > 0)] += weights[w] * p / total
        hits[action] = sum(max(masses) for masses in events.values())
        if action in ("A", "AB"):
            # Verify that choosing after either first sign has the same value.
            for x in SIGNS:
                branch = [m for seen, m in events.items() if seen[0] == x]
                if (
                    sum(map(sum, branch)) != Q(1, 2)
                    or sum(map(max, branch)) * 2 != hits[action]
                ):
                    raise ArithmeticError("asymmetric first probe")
    formula = {"none": Q(1, 2), "A": (1 + D * R * abs(bias)) / 2, "B": P, "AB": P}
    if hits != formula:
        raise ArithmeticError("latent versus conditional predictions")
    return hits


def select(hits, price, choices):
    def score(a):
        probes = len(OBSERVE[a])
        return hits[a] - price * probes, -probes

    return max(choices, key=score)


def summary(cases, price):
    """Expected outcomes for one future tool before seeing calibration data."""
    rows = {p: {"hits": Q(), "checks": Q()} for p in POLICIES}
    for probability, hits in cases:
        actions = {a: a for a in OBSERVE}
        actions["choose_after_A"] = select(hits, price, ("A", "AB"))
        actions["free_choice"] = select(hits, price, OBSERVE)
        for policy, a in actions.items():
            rows[policy]["hits"] += probability * hits[a]
            rows[policy]["checks"] += probability * len(OBSERVE[a])
    for row in rows.values():
        row["cost"] = row["checks"] * price
        row["net"] = row["hits"] - row["cost"]
    return rows


def optimize(grid, policy, horizon):
    """All tied optima. The two calibration checks per old tool are paid once."""
    outcomes = {}
    for n, row in enumerate(grid):
        future = row["per_fresh"][policy]
        hits = horizon * future["hits"]
        cost = horizon * future["cost"]
        setup = row["calibration_cost"]
        outcomes[n] = {
            "expected_hits": hits,
            "calibration_cost": setup,
            "fresh_cost": cost,
            "net": hits - cost - setup,
        }
    best = max(v["net"] for v in outcomes.values())
    return {str(n): v for n, v in outcomes.items() if v["net"] == best}


def study():
    cases = []
    for n in range(13):
        if sum(comb(n, k) * one_condition(n, k) for k in range(n + 1)) != 1:
            raise ArithmeticError("repeated probe mass")
        cases.append([(sum(ws.values()), fresh(ws)) for ws in count_laws(n)])
    data = {}
    for price in COSTS:
        grid = [
            {
                "n": n,
                "calibration_cost": 2 * price * n,
                "per_fresh": summary(case, price),
            }
            for n, case in enumerate(cases)
        ]
        best = {str(h): {p: optimize(grid, p, h) for p in POLICIES} for h in FUTURES}
        data[str(price)] = {"grid": grid, "best_n": best}
    return {
        "probe_accuracy": P,
        "probe_correlation": R,
        "pair_agreement_by_world": {str(w): (1 + w * D * R**2) / 2 for w in SIGNS},
        "single_condition_equal_word_laws_through": 12,
        "posterior_groups_checked": sum(map(len, cases)),
        "prices": data,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
