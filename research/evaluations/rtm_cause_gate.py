"""R779. Reweight transient causes with a first-order ridge fit and exact normalization."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_credit as credit
import torch

from rtm_model.revision_evidence import digest

gate, b, regime = credit.gate, credit.b, credit.regime
N = gate.N


def blind():
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    table, contexts = [], []
    for runs, kind, offset in [(b.RETRIEVAL, "budget", 3), (regime.RUNS, "regime", 5)]:
        arc = b.fresh.read(gate.ROOT / f"rtm-autoresearch-{runs[0]}-{kind}-evidence.json.gz")
        assert digest(arc["sealed"]) == arc["seal"]
        for run in runs:
            groups = arc["sealed"]["data"]["groups"][str(run)]
            for joint, ctx, _ in credit.gather(weights, groups, run, offset):
                table.append(joint)
                contexts.extend(ctx)
    return np.concatenate(table), np.asarray(contexts)


def encode(masses, ctx):
    assert masses.shape == (2 * N, 2, 3, 2) and masses.min() >= 0
    np.testing.assert_allclose(masses.sum((1, 2, 3)), 1, rtol=0, atol=1e-10)
    return [[int(k), v + [0.0] * 4, 0.5] for k, v in zip(ctx, masses.reshape(-1, 12).tolist(), strict=True)]


def gradient(joint):
    target = joint[:, :, 1]
    p = target.sum(1)
    return p, (target - p[:, None] * joint.sum(2))[:, 1:]


def correct(joint, logits):
    scales = np.column_stack([np.ones(len(joint)), np.exp(logits.clip(-2, 2))])
    adjusted = (scales[:, :, None] * joint).sum(1)
    return adjusted[:, 1] / adjusted.sum(1)


def fit(joint, ctx, train_y, x, train, valid, penalty, off=False):
    assert not (train & valid).any() and not train[len(train_y) :].any()
    out = np.full(len(ctx), np.nan)
    for k in range(4):
        i = np.flatnonzero(train & (ctx == k))
        j = np.flatnonzero(valid & (ctx == k))
        values = x[i]
        mu = values.mean(0)
        std = values.std(0)
        std[std < 1e-10] = 1
        basis = np.column_stack([np.ones(len(i)), (values - mu) / std])
        p, g = gradient(joint[i])
        design = (g[:, :, None] * basis[:, None, :]).reshape(len(i), -1)
        coef = np.linalg.solve(design.T @ design + penalty * np.eye(design.shape[1]), design.T @ (train_y[i] - p))
        test = np.zeros_like(x[j]) if off else x[j]
        features = np.column_stack([np.ones(len(j)), (test - mu) / std])
        out[j] = correct(joint[j], features @ coef.reshape(2, -1).T)
    assert np.isfinite(out[valid]).all()
    return out[valid]


def learn(joint, ctx, y, x):
    assert len(y) == N
    earlier = np.arange(len(ctx)) < N
    groups = np.arange(len(ctx)) // 64 % 8
    errors = {}
    for strength in (0.01, 0.1, 1.0, 10.0):
        z = np.full(N, np.nan)
        for group in range(8):
            valid = earlier & (groups == group)
            z[valid[:N]] = fit(joint, ctx, y, x, earlier & ~valid, valid, strength)
        assert np.isfinite(z).all()
        errors[strength] = float(((z - y) ** 2).mean())
    best = min(errors, key=errors.get)
    on, off = [fit(joint, ctx, y, x, earlier, ~earlier, best, ablate) for ablate in (False, True)]
    return on, off, {"lambda": best, "validation": errors[best]}


def study(inputs, ctx, y, proofs):
    raw = np.asarray([v[1][:12] for v in inputs])
    joint = raw.reshape(-1, 2, 3, 2).sum(1)
    features = {"constant": raw[:, :0], "linear": raw, "quadratic": gate.quadratic(raw)}
    models = {}
    for file in proofs:
        p = b.fresh.read(file)
        model = p["model"]
        assert model in regime.MODELS and model not in models and p["input"] == digest(inputs)
        ref = b.fresh.read(gate.ROOT / f"rtm-autoresearch-751-{model}.json.gz")
        assert p["bridge"] == b.fresh.BRIDGES[674][model][1]
        assert all(p[k] == ref[k] for k in ("calibration", "geometry", "public", "report"))
        ordinary = p["ordinary"].values()
        clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
        features[model] = np.asarray(p["aligned"]) - np.asarray(p["anchors"])[ctx, 16:]
        assert features[model].shape == (2 * N, 16)
        models[model] = {"ordinaryPreserved": clean, "sha256": b.decoder.sha256_file(file)}
    predictions = {"direct": gradient(joint[N:])[0]}
    tune = {}
    for k, x in features.items():
        predictions[k], off, tune[k] = learn(joint, ctx, y[:N], x)
        if k in models:
            predictions[k + "/off"] = off
    losses = {k: (v - y[N:]) ** 2 for k, v in predictions.items()}
    novel = np.asarray([credit.trial.experiment.PANELS[g].startswith("novel/") for g in np.arange(N) // 64 % 8])
    for model, row in models.items():
        scores = {
            k: gate.comparison(losses[k] - losses[model], novel)
            for k in ("direct", "constant", "linear", "quadratic", model + "/off")
        }
        row.update(comparisons=scores, advance=row["ordinaryPreserved"] and all(v["pass"] for v in scores.values()))
    return {
        "run": 779,
        "training": N,
        "evaluation": N,
        "newTargets": 0,
        "models": models,
        "input": digest(inputs),
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "settings": tune,
        "forecasts": {k: digest(v.tolist()) for k, v in predictions.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prepare").add_argument("output", type=Path)
    audit = modes.add_parser("audit")
    audit.add_argument("--queries", type=Path, required=True)
    audit.add_argument("proofs", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    masses, ctx = blind()
    rows = encode(masses, ctx)
    if args.mode == "prepare":
        b.fresh.write(args.output, {"rows": rows})
        return
    inputs = b.fresh.read(args.queries)["rows"]
    assert [(r[0], r[2]) for r in rows] == [(r[0], r[2]) for r in inputs]
    np.testing.assert_allclose([r[1] for r in rows], [r[1] for r in inputs], rtol=0, atol=1e-10)
    x, context, labels = gate.load()
    assert np.array_equal(ctx, context)
    credit.validate(masses, x)
    b.decoder.print_report(study(inputs, ctx, labels, args.proofs))


if __name__ == "__main__":
    main()
