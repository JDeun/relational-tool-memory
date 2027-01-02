"""JAGUAR. Integrate frozen event-retention predictions over the true device law."""

import json
import sys
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

STATES = tuple(product((-1, 1), repeat=3))
LOCATIONS = tuple(product((-1, 1), repeat=2))
OBSERVATIONS = tuple(product((-1, 1), repeat=4))
PAYLOADS = tuple(p for p in OBSERVATIONS if prod(p) == 1)
STARTS = tuple(range(15, 19))
BLOCK = len(PAYLOADS) * len(STARTS)
ROWS = len(OBSERVATIONS) * BLOCK
SEEDS = tuple(str(seed) for seed in range(1804201, 1804205))
SITES = ("0", "2", "4", "024")
MODES = ("soft", "hard", "uniform", "reverse", "independent")
METHODS = ("base", "output", "direct") + tuple(
    f"{mode}_{site}" for mode in MODES for site in SITES
)
LAW_DENOM = 16**4


def weight(state, observation):
    """Integer likelihood numerator of this four-sign observation."""
    a, b, s = state
    signal = (5 * a + s, 4 * b - 2 * s, 6 * a * b + s, 5 * s)
    return prod(8 + v * y for v, y in zip(signal, observation, strict=True))


def codes(rows):
    """One location weight vector per observation. Zero dot products predict minus."""
    if len(rows) != len(OBSERVATIONS):
        raise ValueError("expected one vector per observation")
    return "".join(
        str(int(sum(x * y for x, y in zip(row, signs, strict=True)) > 0)) * len(STARTS)
        for row in rows
        for signs in PAYLOADS
    )


def direct(counts):
    if any(
        len(row) != 4 or any(type(n) is not int or n < 0 for n in row) for row in counts
    ):
        raise ValueError("invalid location counts")
    return codes([[n + 1 for n in row] for row in counts])


def oracle():
    """Marginalize the error source, then choose the most probable answer sign."""
    return codes(
        [
            [sum(weight((a, b, s), obs) for s in (-1, 1)) for a, b in LOCATIONS]
            for obs in OBSERVATIONS
        ]
    )


def frozen(nets, expected, best):
    predictions = {}
    for seed in SEEDS:
        row = {k: nets[seed][k]["codes"] for k in METHODS}
        for key, seq in row.items():
            if (
                not isinstance(seq, str)
                or len(seq) != ROWS
                or not set(seq) <= set("01")
            ):
                raise ValueError(f"malformed decisions for {seed} {key}")
        if row["direct"] != expected:
            raise ArithmeticError(f"direct signs disagree on {seed}")
        predictions[seed] = {**row, "oracle": best}
    return predictions


def law():
    """Each row is a state's likelihood, its observation index and all corresponding labels."""
    for state_index, state in enumerate(STATES):
        location = LOCATIONS.index(state[:2])
        truth = "".join(
            str(int(payload[location] > 0)) * len(STARTS) for payload in PAYLOADS
        )
        for index, obs in enumerate(OBSERVATIONS):
            yield state_index, index, weight(state, obs), truth


def ratio(n, d):
    return str(Fraction(n, d))


def tally(predictions, cases):
    per_seed = {}
    state_hits = [0] * len(STATES)
    for seed, seq in predictions.items():
        hits = 0
        for h, i, w, truth in cases:
            labels = seq[i * BLOCK : (i + 1) * BLOCK]
            correct = w * sum(x == y for x, y in zip(labels, truth, strict=True))
            hits += correct
            state_hits[h] += correct
        per_seed[seed] = ratio(hits, len(STATES) * LAW_DENOM * BLOCK)
    scale = len(predictions) * LAW_DENOM * BLOCK
    return {
        "accuracy": ratio(sum(state_hits), len(STATES) * scale),
        "seeds": per_seed,
        "states": [ratio(hits, scale) for hits in state_hits],
    }


def paired(left, right, cases):
    """Remove each entire observation stratum before renormalizing its complement."""
    obs_mass = [0] * len(OBSERVATIONS)
    delta = [0] * len(OBSERVATIONS)
    state_delta = [0] * len(STATES)
    fixes = losses = 0
    for seed, seq in left.items():
        comparison = right[seed]
        for h, i, w, truth in cases:
            obs_mass[i] += w * BLOCK
            start = i * BLOCK
            for a, b, y in zip(
                seq[start : start + BLOCK],
                comparison[start : start + BLOCK],
                truth,
                strict=True,
            ):
                if a == b:
                    continue
                if a == y:
                    fixes += w
                    change = w
                else:
                    losses += w
                    change = -w
                delta[i] += change
                state_delta[h] += change
    total = sum(obs_mass)
    gain = fixes - losses
    if gain != sum(delta) or gain != sum(state_delta):
        raise ArithmeticError("unbalanced changes")
    drop = [Fraction(gain - x, total - m) for x, m in zip(delta, obs_mass, strict=True)]
    return {
        "mean": ratio(gain, total),
        "fixes": ratio(fixes, total),
        "losses": ratio(losses, total),
        "min_drop": str(min(drop)),
        "drop": [str(v) for v in drop],
        "state_losses": [i for i, v in enumerate(state_delta) if v < 0],
    }


def evaluate(kodkod, margay):
    expected = direct(kodkod["counts"])
    best = oracle()
    rows = frozen(margay["nets"], expected, best)
    cases = tuple(law())
    if any(
        sum(w for h, _, w, _ in cases if h == i) != LAW_DENOM
        for i in range(len(STATES))
    ):
        raise ArithmeticError("device likelihood does not normalize")
    rules = {
        method: {seed: row[method] for seed, row in rows.items()}
        for method in (*METHODS, "oracle")
    }
    metrics = {method: tally(pred, cases) for method, pred in rules.items()}
    bound = Fraction(metrics["oracle"]["accuracy"])
    if any(Fraction(a) > bound for v in metrics.values() for a in v["seeds"].values()):
        raise ArithmeticError("exceeded conditional optimum")
    comparisons = {}
    winners = {
        name: []
        for name in ("controls", "with_direct", "controls_drop", "with_direct_drop")
    }
    for site in SITES:
        method = "soft_" + site
        controls = ("base", "uniform_" + site, "reverse_" + site, "output", "direct")
        pairs = {k: paired(rules[method], rules[k], cases) for k in controls}
        for key, row in pairs.items():
            if Fraction(row["mean"]) != Fraction(
                metrics[method]["accuracy"]
            ) - Fraction(metrics[key]["accuracy"]):
                raise ArithmeticError("paired and marginal differences disagree")
        comparisons[method] = pairs
        for group, keys in (("controls", controls[:-1]), ("with_direct", controls)):
            if all(Fraction(pairs[k]["mean"]) > 0 for k in keys):
                winners[group].append(site)
                if all(Fraction(pairs[k]["min_drop"]) > 0 for k in keys):
                    winners[group + "_drop"].append(site)
    return {
        "states": STATES,
        "observations": OBSERVATIONS,
        "rows_per_seed": ROWS,
        "methods": metrics,
        "comparisons": comparisons,
        "winners": winners,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(*(json.loads(Path(name).read_text()) for name in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
