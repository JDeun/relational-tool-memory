"""Reachability and proper-score limits of post-hoc scalar mixing."""

import json
import math
from fractions import Fraction
from itertools import combinations, pairwise

import torch
from rtm_repair_memodaydory_firriverfinch import (
    a,
    acquire,
    agree,
    b,
    dense,
    mix,
    prior,
    rank,
    simulate,
    targets,
    train,
)

SEEDS = range(346101001, 346101009)
EPS = 1.0e-12
PAD = 3.0e-14


def scale(yes, no):
    # All binary64 denominators divide the largest one.
    values = [v.as_integer_ratio() for v in [*yes, *no, EPS, PAD]]
    m = max(v for _, v in values)
    q = [x * (m // v) for x, v in values]
    return q[:4], q[4:8], q[8], q[9], m


def interval(constraints):
    # Each tuple means intercept + q*slope >= 0, or > 0 for an open boundary.
    lo, hi = Fraction(0), Fraction(1)
    left = right = False
    for a0, b0, strict in constraints:
        if b0 == 0:
            if a0 < 0 or (strict and a0 == 0):
                return None
            continue
        point = Fraction(-a0, b0)
        if b0 > 0:
            if point > lo:
                lo, left = point, strict
            elif point == lo:
                left = left or strict
        else:
            if point < hi:
                hi, right = point, strict
            elif point == hi:
                right = right or strict
        if lo > hi or (lo == hi and (left or right)):
            return None
    return lo, hi, left, right


def feasible(n, v, eps, pad, need_float=False):
    result = {}
    for j in range(4):
        # j must be eligible, and some candidate must disqualify every earlier i.
        common = [(eps + pad + n[j] - n[i], v[j] - v[i], False) for i in range(4)]
        for k in range(j, 4):
            bounds = interval(
                common
                + [(n[k] - n[i] - eps + pad, v[k] - v[i], True) for i in range(j)]
            )
            if not bounds:
                continue
            lo, hi, left, right = bounds
            if need_float:
                t = float(lo)
                if t < lo or (left and t == lo):
                    t = math.nextafter(t, math.inf)
                if t > hi or (right and t == hi):
                    continue
                result[j] = t
            else:
                result[j] = (lo + hi) / 2
            break
    return result


def partition(n, v, eps):
    cuts = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(4), 2):
        if v[i] == v[j]:
            continue
        for delta in (-eps, 0, eps):
            q = Fraction(n[j] - n[i] + delta, v[i] - v[j])
            if 0 < q < 1:
                cuts.add(q)
    cuts = sorted(cuts)

    def exact(q):
        raw = [x * q.denominator + d * q.numerator for x, d in zip(n, v, strict=True)]
        bound = max(raw) - eps * q.denominator
        return next(i for i, x in enumerate(raw) if x >= bound)

    points = cuts + [(x + y) / 2 for x, y in pairwise(cuts)]
    return [(q, exact(q)) for q in points]


def examine(yes, no):
    y, n, eps, pad, m = scale(yes, no)
    v = [a1 - b1 for a1, b1 in zip(y, n, strict=True)]
    pts = partition(n, v, eps)
    exact = {k for _, k in pts}
    assert exact == set(feasible(n, v, eps, 0))
    outer = set(feasible(n, v, eps, pad))
    inner = feasible(n, v, eps, -pad, True)
    assert set(inner) <= exact <= outer

    def actual(t):
        w = float(t)
        z = [a1 * w + b1 * (1 - w) for a1, b1 in zip(yes, no, strict=True)]
        threshold = max(z) - EPS
        return next(i for i, x in enumerate(z) if x >= threshold)

    assert all(actual(q) == k for k, q in inner.items())
    samples = [actual(q) for q, _ in pts]
    assert set(samples) <= outer
    mismatches = sum(x != k for x, (_, k) in zip(samples, pts, strict=True))
    size = sum(x * x for x in v)
    floor = []
    choices = []
    for k in range(4):
        r = [m * (i == k) - z for i, z in enumerate(n)]
        num = sum(x * d for x, d in zip(r, v, strict=True))
        q = min(size, max(0, num))
        den = size or 1
        gap = sum((x * den - q * d) ** 2 for x, d in zip(r, v, strict=True))
        floor.append(gap / (m * den) ** 2)
        choices.append(q / den)

    def mask(keys):
        return sum(1 << k for k in keys)

    return [
        mask(inner),
        mask(exact),
        mask(outer),
        mask(set(samples)),
        len(pts),
        mismatches,
        floor,
        choices,
    ]


def certificate(components):
    left, right = [z.tolist() for z in components.chunk(2)]
    return {
        "yes": left,
        "no": right,
        "limits": [
            [examine(u, v) for u, v in zip(a1, b1, strict=True)]
            for a1, b1 in zip(left, right, strict=True)
        ],
    }


def study(seeds):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    data, sealed, ctx = acquire(first, coef, models, n)

    def replay(corrected):
        archives = []
        for _, flips, ar in ctx:
            if corrected:
                ar = [
                    (q, y ^ int(bit), c)
                    for (q, y, c), bit in zip(ar, flips, strict=True)
                ]
            archives.append(ar)
        priors = prior.split(archives, coef)
        result = simulate(data, core, "flat", priors, gamma)
        certain = b.forward([priors[0], *data[1:]], core, "flat", 0)
        return priors, result, certain, b.fingerprint([*result[:4], certain])

    old = replay(False)
    new = replay(True)
    for tag, reference in ((False, old), (True, new)):
        repeated = replay(tag)
        assert reference[-1] == repeated[-1] and reference[1][-1] == repeated[1][-1]
        assert torch.equal(reference[1][0], repeated[1][0])
    parts = old[0]
    y, w, components, logratio, _ = old[1]
    off, w0, comp0, _, _ = simulate(data, core, "flat", parts, 0)
    y2, w2, comp2 = dense(data, core, parts, gamma)
    pp = prior.branches(data, core, "flat", parts)
    ref, rw = prior.predict(pp, 1)
    errors = [
        agree(y, y2),
        agree(components, comp2),
        (w - w2).abs().max().item(),
        agree(y[:, :1], off[:, :1]),
        agree(off, ref),
        agree(comp0, torch.cat(pp[:2])),
        (rw - w0).abs().max().item(),
    ]
    pred = {
        "memory": y,
        "feedback_off": off,
        "trust_only": old[2],
        "repair_only": new[1][0],
        "fixed": new[2],
        "transition_only": mix(components, w0),
        "read_only": mix(comp0, w),
    }
    for key, g in (("negative", -gamma), ("plus", 4), ("minus", -4)):
        pred[key] = simulate(data, core, "flat", parts, g)[0]
    probes = []
    for j in range(20):
        erased = simulate(data, core, "flat", parts, gamma, j)[0]
        errors.append(agree(y[:, : j + 1], erased[:, : j + 1]))
        if j < 19:
            probes.append(
                [
                    (y[:, j + 1] - erased[:, j + 1]).abs().amax(1).tolist(),
                    rank(erased[:, j + 1]).tolist(),
                ]
            )
    for kind in b.KINDS:
        pred[kind + "_off"] = b.forward(data, core, kind, 0)
        if kind == "flat":
            continue
        pred[kind + "_same"] = simulate(data, core, kind, parts, gamma)[0]
        pred[kind + "_fit"] = simulate(data, core, kind, parts, fits[kind][0])[0]
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    for tag in ("adjust", "calibrated"):
        pred[tag] = a.r.forward(
            data, models[tag], torch.zeros(80, dtype=y.dtype), "memory", 1.0
        )
    errors.append(agree(pred["full_off"], pred["adjust"]))
    assert max(errors) < 1.0e-10
    for val in pred.values():
        rank(val)
    # Both sets, including the corrected replay, are locked before opening labels.
    repaired = simulate(data, core, "flat", new[0], 0)
    audits = [certificate(comp0), certificate(repaired[2])]
    pred["repair_off"] = repaired[0]
    gold = targets(sealed, y)
    return {
        "audits": audits,
        "training": fits,
        "checks": count,
        "errors": errors,
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "gold": gold.tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "trust": w.tolist(),
        "evidence": logratio.tolist(),
        "restored": [old[-1], new[-1], old[1][-1], new[1][-1]],
        "probes": probes,
        "histories": [[at, any(flips)] for at, flips, _ in ctx],
        "damage": [sum(flips) for _, flips, _ in ctx],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
