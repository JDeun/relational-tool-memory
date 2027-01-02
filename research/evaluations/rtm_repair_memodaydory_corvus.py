"""CORVUS. Exact held-environment evaluation with polarity reversal checks."""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb, lcm, prod

import rtm_repair_memodaydory_davis as d
import rtm_repair_memodaydory_ephemeris as ep

ENVIRONMENTS = tuple(product(d.NOISE, d.EDGE))
SIGMA = (-1, 0, 1)
METHODS = ("full", "omitted", "known")
N = 8


def reverse_bins(row):
    return row[:3][::-1] + row[3:][::-1]


def reflect(kind, name):
    """Reverse Z and E, both as observations and in the requested answer."""
    action, text = name.split()
    answers = text.split("/")[::-1]
    if kind != "F":
        answers = [v[:-1] + str(1 - int(v[-1])) for v in answers]
    return action + " " + "/".join(answers)


def distribution():
    probs = [
        d.histogram(ep.law(noise, edge, t))
        for noise, edge in ENVIRONMENTS
        for t in SIGMA
    ]
    scale = lcm(*(v.denominator for row in probs for v in row))
    bins = [tuple(int(x * scale) for x in p) for p in probs]
    # Swapping both columns reverses the error sign on each event.
    for i, row in enumerate(bins):
        if reverse_bins(row) != bins[i + 2 - 2 * (i % 3)]:
            raise ArithmeticError("wrong polarity transformation")
    return bins, scale


def history_rows(bins):
    moments = [d.mix(row, d.ROWS) for row in bins]
    for sample, _, mult in d.histories(N):
        weights = [mult * prod(row[j] for j in sample) for row in bins]
        # Uniform priors cancel in maximization. Keep trial mass for scoring.
        groups = [
            d.mix(weights[i : i + 3], moments[i : i + 3])
            for i in range(0, len(bins), 3)
        ]
        full = tuple(map(sum, zip(*groups, strict=True)))
        yield full, groups


def coefficients(kind):
    """Score forms on (mass,A,G,B,C). Verify every reflected policy by linearity."""
    names = d.labels(kind)
    perm = [names.index(reflect(kind, label)) for label in names]
    basis = [tuple(int(i == j) for i in range(5)) for j in range(5)]
    forms = [tuple(d.scores(kind, label, v)[-1] for v in basis) for label in names]
    for i, j in enumerate(perm):
        if perm[j] != i:
            raise ArithmeticError("reflection is not involutive")
        for v, sign in zip(basis, (1, -1, 1, -1, 1), strict=True):
            left = d.scores(kind, names[i], v)
            right = d.scores(kind, names[j], v)
            if left != tuple(sign * x for x in right):
                raise ArithmeticError("policy values are not equivariant")
    return names, perm, forms


def scores(moments, forms):
    n, a, g, b, c = moments
    return [n * i + a * j + g * k + b * u + c * v for i, j, k, u, v in forms]


def choices(values, perm):
    """First optimizer here and first reflected optimizer mapped back."""
    best = max(values)
    i = values.index(best)
    j = min((idx for idx, x in enumerate(values) if x == best), key=perm.__getitem__)
    return i, j


def comparisons(rows, kind, scale):
    names, perm, forms = coefficients(kind)
    accum = [[[0] * 4 for _ in METHODS] for _ in ENVIRONMENTS]
    ties = [[[0, 0] for _ in METHODS] for _ in ENVIRONMENTS]
    changes = [[0, 0, 0] for _ in ENVIRONMENTS]
    masses = [0] * len(ENVIRONMENTS)
    for full, groups in rows:
        total = scores(full, forms)
        for ix, trial in enumerate(groups):
            mass = trial[0]
            if not mass:
                continue
            if full[0] <= mass:
                raise ArithmeticError("unsupported omitted prior")
            masses[ix] += mass
            known = scores(trial, forms)
            reduced = [x - y for x, y in zip(total, known, strict=True)]
            selected = []
            for index, values in enumerate((total, reduced, known)):
                decision, paired = choices(values, perm)
                selected.append(decision)
                result = d.scores(kind, names[decision], trial)
                if known[decision] != result[-1]:
                    raise ArithmeticError("linear payoff mismatch")
                for col, value in enumerate(result):
                    accum[ix][index][col] += value
                if decision != paired:
                    ties[ix][index][0] += mass
                    if known[decision] != known[paired]:
                        ties[ix][index][1] += mass
            first, omit, oracle = selected
            if known[oracle] < max(known[first], known[omit]):
                raise ArithmeticError("known-environment posterior failed")
            if first != omit:
                changes[ix][0] += mass
                changes[ix][1] += mass * int(known[first] > known[omit])
                changes[ix][2] += mass * int(known[first] < known[omit])
    denom = len(SIGMA) * scale ** (N + 1)
    result = []
    for i, (noise, edge) in enumerate(ENVIRONMENTS):
        if masses[i] != denom:
            raise ArithmeticError("trial probabilities")
        row = {"kind": kind, "env": i, "noise": noise, "edge_mass": edge}
        row["symmetry"] = {}
        for idx, method in enumerate(METHODS):
            values = accum[i][idx]
            row[method] = {
                key: Q(v, 128 * denom) for key, v in zip(d.FIELDS, values, strict=True)
            }
            row["symmetry"][method] = {
                key: Q(v, denom)
                for key, v in zip(
                    ("label_mismatch", "trial_net_mismatch"), ties[i][idx], strict=True
                )
            }
        row["full_minus_omitted"] = row["full"]["net"] - row["omitted"]["net"]
        row["known_minus_omitted"] = row["known"]["net"] - row["omitted"]["net"]
        row["policy_change"] = {
            key: Q(v, denom)
            for key, v in zip(("different", "loss", "gain"), changes[i], strict=True)
        }
        result.append(row)
    return result


def study():
    bins, scale = distribution()
    histories = list(history_rows(bins))
    if len(histories) != comb(N + 5, 5):
        raise ArithmeticError("histogram enumeration")
    rows = []
    average = {}
    for kind in ep.KINDS:
        block = comparisons(histories, kind, scale)
        rows.extend(block)
        average[kind] = {
            method: {k: sum(r[method][k] for r in block) / len(block) for k in d.FIELDS}
            for method in METHODS
        }
    return {
        "study": "CORVUS",
        "n": N,
        "histograms": len(histories),
        "environments": len(ENVIRONMENTS),
        "trial": "Each row integrates the indicated test environment over all sigma, histories and future events.",
        "priors": "full: all 15 equally; omitted: other 14 equally; known: test environment alone. Sigma always uniform.",
        "policy_change": "Omitted versus full, weighted by the test histogram law. Loss and gain use conditional test net.",
        "symmetry": "Every reflected policy preserves all four payoffs under reflected data. Mismatches compare tie-broken decisions, and conditional trial net after tie-breaking.",
        "rows": rows,
        "average": average,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True))
