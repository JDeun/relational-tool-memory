"""R3809-3820. Bound a shared fallback function against five simultaneous objectives."""

import argparse
import json
from fractions import Fraction

import numpy as np
import rtm_carry_online_budget_fallback_score as fallback
import torch

score = fallback.score
ROOT = score.factor.ROOT
PATH = ROOT / "rtm-autoresearch-3808-fallback-score.json"
NAMES = ("constant", "immediate", "age", "stageAge", "direction", "magnitude")


def material(ref, check):
    blocks = []
    targets = []
    control = 5 if check else 9
    for i, (panel, meta) in enumerate(
        zip(score.prior.panels(), score.study.old.metadata(), strict=True)
    ):
        n, p, q, w, y, step, *_ = panel
        assert n == meta[0] == score.factor.RUNS[i]
        trial = ref["trials"][str(n)]
        targets.append(max(0, max(trial["mean"])))
        num, lock = score.factor.alignment.SOURCES[i]
        source = ROOT / f"rtm-autoresearch-{num}-pool-inputs.npz"
        assert fallback.previous.sha(source) == lock
        with np.load(source) as f:
            u = f["steps"][:, 5] + 2
            np.testing.assert_array_equal(step, f["steps"][:, 6])
        times = np.arange(64)
        start = np.maximum(
            u[:, None], np.where(times >= step[:, None], step[:, None], -1)
        )
        age = times - start
        stage = start > u[:, None]
        ab = score.study.cross_predictions(i)[0]
        fixed = ab + 0.8 * (q - ab)
        for t, schedule in enumerate(score.factor.seal.SCHEDULES):
            d = fixed[t] - p[t]
            assert not np.where(age[:, None] < 0, d, 0).any()
            take = (d != 0) & (w[t, :, :, None] > 0)
            h, r, k = np.where(take)
            a = age[h, k]
            g = a + 64 * stage[h, k]
            delta = d[take]
            sg = 2 * g + (delta > 0)
            mag = 4 * sg + np.searchsorted([0.001, 0.01, 0.1], abs(delta), side="right")
            keys = np.stack([np.zeros_like(a), a == 0, a, g, sg, mag])
            residual = y[h, k] - p[t][take]
            weights = np.zeros((5, len(h)))
            assert meta[2]["all"].all()
            weights[i] = w[t, h, r] / (2 * 256 * 64)
            if i == 2:
                change = meta[2]["change"] & (np.arange(256)[:, None] >= 128)
                weights[3 + t] = w[t, h, r] * change[h, k] / change.sum()
            blocks.append((keys, weights, residual, delta))
    keys, weights, residual, delta = [
        np.concatenate(z, axis=-1) for z in zip(*blocks, strict=True)
    ]
    weights *= 1e6
    targets = np.array([*targets, 0, 0]) * 1e6
    rows = ref["trials"]["3456"]["rows"]
    end = (
        np.array(
            [v["mean"][control] for v in ref["trials"].values()]
            + [
                rows[f"shifted/{s}/change"][control]
                for s in score.factor.seal.SCHEDULES
            ]
        )
        * 1e6
    )

    def direct(beta):
        return weights @ (residual**2 - (residual - delta * beta) ** 2) - targets

    np.testing.assert_array_equal(direct(0), -targets)
    np.testing.assert_allclose(direct(1) + targets, end, rtol=0, atol=1e-8)
    return keys, weights * (2 * residual * delta), weights * delta**2, targets, direct


def optimum(b, c, w):
    linear = w @ b
    square = w @ c
    return np.divide(
        linear, 2 * square, out=np.zeros_like(linear), where=square > 0
    ).clip(0, 1)


def certify(b, c, target, w):
    # Treat each float64 moment as a rational and normalize dual weights exactly.
    f = Fraction.from_float
    factors = list(map(f, w.tolist()))

    def mix(x):
        return sum(p * f(float(a)) for a, p in zip(x, factors, strict=True)) / sum(
            factors
        )

    value = -mix(target)
    for linear, square in zip(b.T, c.T, strict=True):
        m, n = mix(linear), mix(square)
        if m > 0:
            value += m - n if m >= 2 * n else m * m / (4 * n)
    return float(value)


def solve(key, b0, c0, target, direct):
    indices, idx = np.unique(key, return_inverse=True)
    b, c = [np.stack([np.bincount(idx, row) for row in matrix]) for matrix in (b0, c0)]

    def margins(x):
        return b @ x - c @ (x * x) - target

    lower = -np.inf
    upper = np.inf
    w = np.full(5, 0.2)
    for it in range(600):
        x = optimum(b, c, w)
        values = margins(x)
        dual = float(w @ values)
        if dual < upper:
            upper = dual
            witness = w.copy()
        if values.min() > lower:
            lower = float(values.min())
            beta = x.copy()
        if upper - lower < 1e-7:
            break
        # Transfer dual mass from the largest active margin to the smallest.
        src = np.where(w > 1e-13, values, -np.inf).argmax()
        dst = values.argmin()
        if src == dst:
            break
        direction = np.eye(5)[dst] - np.eye(5)[src]
        left, right = 0.0, w[src] - 1e-14
        for _ in range(42):
            mid = (left + right) / 2
            if direction @ margins(optimum(b, c, w + mid * direction)) < 0:
                left = mid
            else:
                right = mid
        w += left * direction
        assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
    exact = certify(b, c, target, witness)
    achieved = direct(beta[idx])
    error = max(abs(achieved - margins(beta)).max(), abs(exact - upper))
    assert error < 1e-8 and lower <= exact + 1e-8
    return {
        "iterations": it + 1,
        "cells": len(indices),
        "dualWeights": witness.tolist(),
        "upper": exact,
        "lower": float(achieved.min()),
        "margins": achieved.tolist(),
        "maxError": float(error),
        "status": "excluded"
        if exact < -1e-4
        else "feasible"
        if achieved.min() > 1e-4
        else "unresolved",
    }


def analytic_checks():
    # At x=1/4 the increasing and decreasing margins intersect at -5/16.
    key = np.array([0, 0])
    target = np.array([0.75, 0, 0, 0, 0])
    b = np.zeros((5, 2))
    c = np.zeros_like(b)
    b[0, 0] = 2
    b[1, 1] = -1
    c[0, 0] = c[1, 1] = 1

    def literal(x):
        return np.array([1 - (1 - x[0]) ** 2 - 0.75, 0.25 - (0.5 + x[1]) ** 2, 0, 0, 0])

    conflict = solve(key, b, c, target, literal)
    for end in ("lower", "upper"):
        assert abs(conflict[end] + 5 / 16) < 1e-7
    separate = solve(np.arange(2), b, c, target, literal)
    assert separate["status"] == "unresolved" and abs(separate["lower"]) < 1e-7
    # A shared interior optimum, all constraints equal.
    b = c = np.full((5, 2), 0.25)
    pos = solve(
        key, b, c, np.zeros(5), lambda x: np.full(5, 0.125 - 0.5 * (0.5 - x[0]) ** 2)
    )
    assert pos["lower"] == pos["upper"] == 0.125


def report(check):
    analytic_checks()
    path = fallback.PATH if check else PATH
    ref = json.loads(path.read_text())
    if check:
        assert fallback.previous.sha(path) == fallback.LOCK
    else:
        assert ref["run"] == 3808 and ref["names"] == list(fallback.NAMES)
        assert ref["source"] == fallback.LOCK and ref["registration"] == "541749c8"
    keys, b, c, target, direct = material(ref, check)
    results = {}
    for name, key in zip(NAMES, keys, strict=True):
        results[name] = solve(key, b, c, target, direct)
    for i, name in enumerate(NAMES):
        assert all(
            results[s]["lower"] <= results[name]["upper"] + 1e-8 for s in NAMES[:i]
        )
    if check:
        print("R3776 controls verified", max(v["maxError"] for v in results.values()))
        return
    print(
        json.dumps(
            {
                "run": 3820,
                "registration": "bfce9734",
                "source": fallback.previous.sha(path),
                "microBrierTargets": target.tolist(),
                "rows": results,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    report(parser.parse_args().check)
