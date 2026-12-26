"""R775. Fit bounded trust corrections on earlier outcomes, conditional on history relevance."""

import argparse
from pathlib import Path

import numpy as np
import rtm_regime_orders as orders
import torch

from rtm_model.revision_evidence import digest

b, regime, trial = orders.b, orders.regime, orders.trial
ROOT = orders.ROOT
N = 2048


def load():
    old = b.fresh.read(ROOT / "rtm-autoresearch-747-budget-evidence.json.gz")
    assert digest(old["sealed"]) == old["seal"]
    data = old["sealed"]["data"]
    a = np.asarray(orders.pop.regions.paths(data))
    cases = data["cases"]
    selected = np.asarray([c["swapped"] for c in cases]).reshape(32, 64)
    assert (selected[:, :1] == selected).all()
    first = a[np.arange(32), selected[:, 0].astype(int)]
    labels = orders.pop.observed(old)
    contexts = [c["ctx"] for c in cases]
    np.testing.assert_allclose(first[..., 2].ravel(), [c["direct"]["gain"] for c in cases], rtol=0, atol=1e-10)
    fresh = b.fresh.read(ROOT / "rtm-autoresearch-756-regime-evidence.json.gz")
    assert digest(fresh["sealed"]) == fresh["seal"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    later = []
    observed = []
    for run in regime.RUNS:
        trial.select_fixture(run)
        groups = fresh["sealed"]["data"]["groups"][str(run)]
        for j, (pair, ctx, _, _) in enumerate(regime.streams(weights, groups, None)):
            swap = int(digest([run, j % 8, "swap"]), 16) % 2 == j // 8
            later.append(pair[int(swap)][0])
            contexts.extend(ctx)
            s = groups[j]
            packets = fresh["outcomes"][s["meta"]["name"]]
            observed.extend(
                trial.verified_outcome(s["meta"], row, p, fresh["seal"], s["split"])
                for row, p in zip(s["rows"], packets, strict=True)
            )
    x = np.concatenate([first, np.asarray(later)]).reshape(-1, 4)
    y = np.concatenate([labels.ravel(), observed])
    assert len(contexts) == len(x) == len(y) == 2 * N
    return x, np.asarray(contexts), y


def encode(x, ctx):
    a, c, d, r = x.T
    mass = np.stack([r * (1 - a), r * a, (1 - r) * (1 - c), (1 - r) * c], axis=1)
    np.testing.assert_allclose(mass[:, 1] + mass[:, 3], d, atol=1e-10, rtol=0)
    assert mass.min() >= -1e-12
    return [[int(k), row, 0.5] for k, row in zip(ctx, np.tile(mass.clip(0) / 4, (1, 4)).tolist(), strict=True)]


def quadratic(x):
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack([x, x[:, i] * x[:, j]])


def fit(x, ctx, train_y, features, train, valid, penalty, off=False):
    a, c, d, r = x.T
    diff = a - c
    pred = np.full(len(x), np.nan)
    assert not (train & valid).any() and not train[len(train_y) :].any()
    for k in range(4):
        ii = np.flatnonzero(train & (ctx == k))
        jj = np.flatnonzero(valid & (ctx == k))
        v = features[ii]
        m = v.mean(0)
        s = v.std(0)
        s[s < 1e-10] = 1
        design = np.column_stack([np.ones(len(v)), (v - m) / s]) * diff[ii, None]
        w = np.linalg.solve(design.T @ design + penalty * np.eye(design.shape[1]), design.T @ (train_y[ii] - d[ii]))
        z = features[jj] if not off else np.zeros_like(features[jj])
        weight = np.clip(r[jj] + w[0] + ((z - m) / s) @ w[1:], 0, 1)
        pred[jj] = c[jj] + weight * diff[jj]
    assert np.isfinite(pred[valid]).all()
    return pred[valid]


def tune(x, ctx, train_y, features):
    assert len(train_y) == N
    earlier = np.arange(len(x)) < N
    groups = np.arange(len(x)) // 64 % 8
    errors = {}
    for penalty in (0.1, 1.0, 10.0, 100.0):
        z = np.full(N, np.nan)
        for g in range(8):
            val = earlier & (groups == g)
            z[val[:N]] = fit(x, ctx, train_y, features, earlier & ~val, val, penalty)
        assert np.isfinite(z).all()
        errors[penalty] = float(((z - train_y) ** 2).mean())
    choice = min(errors, key=errors.get)
    values = [fit(x, ctx, train_y, features, earlier, ~earlier, choice, off) for off in (False, True)]
    return *values, {"lambda": choice, "validationBrier": errors[choice]}


def comparison(delta, novel):
    index = np.arange(32).reshape(2, 2, 8)
    draw = np.random.default_rng(77501).integers(0, 2, (10000, 2, 2, 8))
    panel = index[np.arange(2)[None, :, None, None], draw, np.arange(8)].reshape(10000, 32)
    means = delta.reshape(32, 64).mean(1)
    ci = np.quantile(means[panel].mean(1), [0.025, 0.975]).tolist()
    gain = float(means.mean())
    unseen = float(delta[novel].mean())
    return {"gain": gain, "interval": ci, "novel": unseen, "pass": gain >= 0.002 and ci[0] > 0 and unseen >= 0}


def verified_rows(x, ctx, source):
    expected = encode(x, ctx)
    if source is None:
        return expected
    assert len(source) == len(expected)
    for (k, m, q), (index, v, p) in zip(source, expected, strict=True):
        assert k == index and p == q
    np.testing.assert_allclose([t[1] for t in source], [t[1] for t in expected], rtol=0, atol=1e-10)
    return source


def study(x, ctx, y, files, queries=None, output=None):
    rows = verified_rows(x, ctx, queries)
    mass = np.asarray([row[1][:4] for row in rows]) * 4
    features = {"cells": mass, "cells2": quadratic(mass), "inputs2": quadratic(x[:, [0, 1, 3]])}
    proof = {}
    for f in files:
        p = b.fresh.read(f)
        model = p["model"]
        assert model in regime.MODELS and model not in proof and digest(rows) == p["input"]
        ref = b.fresh.read(ROOT / f"rtm-autoresearch-751-{model}.json.gz")
        assert p["bridge"] == b.fresh.BRIDGES[674][model][1]
        assert all(p[k] == ref[k] for k in ("calibration", "geometry", "report", "public"))
        ordinary = p["ordinary"].values()
        clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
        features[model] = np.asarray(p["aligned"]) - np.asarray(p["anchors"])[ctx, 16:]
        assert features[model].shape == (2 * N, 16)
        proof[model] = {"sha256": b.decoder.sha256_file(f), "ordinaryPreserved": clean}
    predictions = {"direct": x[N:, 2]}
    settings = {}
    for k, f in features.items():
        predictions[k], off, settings[k] = tune(x, ctx, y[:N], f)
        if k in proof:
            predictions[k + "/off"] = off
    if output is not None:
        b.fresh.write(
            output,
            {
                "forecasts": {k: v.tolist() for k, v in predictions.items()},
                "regenerated": encode(x, ctx),
                "labels": y.tolist(),
            },
        )
    a, c = x[N:, 0], x[N:, 1]
    target = y[N:]
    predictions.update(use=a, ignore=c, oracle=np.where((a - target) ** 2 < (c - target) ** 2, a, c))
    losses = {k: (p - target) ** 2 for k, p in predictions.items()}
    novel = np.asarray([trial.experiment.PANELS[g].startswith("novel/") for g in np.arange(N) // 64 % 8])
    for model, meta in proof.items():
        scores = {
            k: comparison(losses[k] - losses[model], novel)
            for k in ("direct", "cells", "cells2", "inputs2", model + "/off")
        }
        meta.update(comparisons=scores, advance=meta["ordinaryPreserved"] and all(s["pass"] for s in scores.values()))
    return {
        "run": 775,
        "input": digest(rows),
        "newTargets": 0,
        "training": N,
        "evaluation": N,
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "tuning": settings,
        "proof": proof,
        "forecasts": {k: digest(v.tolist()) for k, v in predictions.items() if k != "oracle"},
    }


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prepare").add_argument("output", type=Path)
    audit = modes.add_parser("audit")
    audit.add_argument("proofs", type=Path, nargs="+")
    audit.add_argument("--queries", type=Path)
    audit.add_argument("--export", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    x, ctx, y = load()
    if args.mode == "prepare":
        b.fresh.write(args.output, {"rows": encode(x, ctx)})
    else:
        rows = b.fresh.read(args.queries)["rows"] if args.queries else None
        b.decoder.print_report(study(x, ctx, y, args.proofs, rows, args.export))


if __name__ == "__main__":
    main()
