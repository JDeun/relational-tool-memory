"""SHOAL. Exact value of a single validation call under the declared prior.

This module uses no empirical prompts, decisions, or model parameters.
"""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import product

from rtm_repair_memodaydory_shoal_exact import brute

ARMS = ("skip", "effect0", "effect1", "orientation", "role")
HALF = F(1, 2)


def call(mean, p, slope, error):
    # A binary observation Z with mass z and Cov(Y,Z)=c has two
    # posteriors mean+c/z and mean-c/(1-z). Each is scored on its own branch.
    z = error + (1 - 2 * error) * p
    c = (1 - 2 * error) * slope * p * (1 - p)
    result = defaultdict(F)
    for mass, delta in ((z, c), (1 - z, -c)):
        if not mass:
            continue
        posterior = mean + delta / mass
        if not 0 <= posterior <= 1:
            raise ArithmeticError("Non-probability")
        result["accuracy"] += mass * max(posterior, 1 - posterior)
        result["brier"] += mass * posterior * (1 - posterior)
        result["defer"] += mass * (F(1, 4) <= posterior <= F(3, 4))
        result["flip"] += mass * ((posterior > HALF) != (mean > HALF))
    return dict(result)


def moments(m, h, r, error=F(1, 5)):
    lane = h * (1 - r) + (1 - h) * r
    mean = (1 - lane) * m[0] + lane * m[1]
    diff = m[1] - m[0]
    return {
        "skip": call(mean, F(0), F(0), F(0)),
        "effect0": call(mean, m[0], 1 - lane, error),
        "effect1": call(mean, m[1], lane, error),
        "orientation": call(mean, h, (1 - 2 * r) * diff, error),
        "role": call(mean, r, (1 - 2 * h) * diff, error),
    }


def choose(metrics, arms, metric):
    def key(k):
        b = metrics[k]
        if metric == "accuracy":
            return (-b["accuracy"], k != "skip", b["brier"])
        if metric == "brier":
            return (b["brier"], -b["accuracy"], k != "skip")
        raise ValueError("Unknown utility")

    return min(arms, key=key)


def decisions(metrics):
    selected = choose(metrics, ARMS, "accuracy")
    return {
        "skip": "skip",
        "effectsAccuracy": choose(metrics, ARMS[:3], "accuracy"),
        "effectsBrier": choose(metrics, ARMS[:3], "brier"),
        "allAccuracy": selected,
        "allBrier": choose(metrics, ARMS, "brier"),
        "allCost": selected
        if metrics[selected]["accuracy"] - metrics["skip"]["accuracy"] > F(1, 100)
        else "skip",
    }


def scenarios():
    for i, j, n, q in product(range(6), range(6), range(4), range(9)):
        if (i + j) % 2 == 0:
            continue
        h = (F(1, 28), F(1, 4), F(3, 4), F(27, 28))[n]
        weight = (
            F(1, 18) * F((7, 9, 9, 7)[n], 32) * (F(3, 7) if q in (0, 8) else F(1, 49))
        )
        tags = (
            "all",
            "explicit" if q in (0, 8) else "unspecified",
            "unanimous" if n in (0, 3) else "split",
        )
        yield (
            (F(i + 1, 7), F(j + 1, 7)),
            h,
            F(q, 8),
            weight,
            (*tags, "-".join(tags[1:])),
        )


def check():
    counts = defaultdict(int)
    masses = defaultdict(F)
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(F)))
    alternatives = defaultdict(F)
    for m, h, r, weight, tags in scenarios():
        metrics = moments(m, h, r)
        if metrics != brute(m, h, r):
            raise ArithmeticError("Direct and enumerated conditional risks differ")
        chosen = decisions(metrics)
        best = metrics[chosen["effectsAccuracy"]]["accuracy"]
        for arm in ("orientation", "role"):
            if metrics[arm]["accuracy"] > best:
                alternatives[arm] += weight
        for tag in tags:
            masses[tag] += weight
            counts[tag] += 1
            for name, k in chosen.items():
                stats = cells[tag][name]
                for key, x in metrics[k].items():
                    stats[key] += weight * x
                for arm in ARMS:
                    stats[arm] += weight * (arm == k)
                stats["calls"] += weight * (k != "skip")
    if counts["all"] != 648 or masses["all"] != 1:
        raise ValueError("Invalid population")
    summary = {
        tag: {
            name: {k: str(v / masses[tag]) for k, v in stats.items()}
            for name, stats in group.items()
        }
        for tag, group in cells.items()
    }
    a = cells["all"]["allAccuracy"]
    baseline = cells["all"]["effectsAccuracy"]
    return {
        "groups": summary,
        "cases": dict(counts),
        "mass": {k: str(v) for k, v in masses.items()},
        "beatsBestEffectMass": {
            k: str(alternatives[k]) for k in ("orientation", "role")
        },
        "strict": a["accuracy"] > baseline["accuracy"]
        and a["calls"] < baseline["calls"],
    }


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True, indent=2))
