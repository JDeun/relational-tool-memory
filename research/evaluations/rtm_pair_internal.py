"""R816. Calibrate trust in anonymous experiences from frozen model states."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_notice_trial as lm
import rtm_pair_compatibility as task

pair, b, ROOT = task.pair, task.b, task.ROOT


def decode(x):
    joint = x.reshape(*x.shape[:-1], 2, 4, 2) * 2
    w = joint.sum(-1)
    assert np.all(w > 0)
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12, rtol=0)
    p = joint[..., 1] / w
    np.testing.assert_allclose(p[..., 0, :], p[..., 1, :], atol=1e-12, rtol=0)
    return p[..., 0, :], w[..., 0, :], w[..., 1, :]


def ridge(train, residual, test):
    x = lm.flatten(train)
    y = lm.flatten(residual)
    mu, std = x.mean(0), x.std(0)
    std[std < 1e-10] = 1
    z = (x - mu) / std
    coef = np.linalg.solve(z.T @ z + np.eye(x.shape[1]), z.T @ (y - y.mean(0)))
    return y.mean(0) + ((test - mu) / std) @ coef


def correction(base, delta):
    q = np.maximum(0, base + delta)
    assert np.isfinite(q).all() and np.all(q.sum(-1) > 0)
    return q / q.sum(-1, keepdims=True)


def metrics(p, w, y, novel, truth):
    np.testing.assert_allclose(w.sum(-1), 1, rtol=0, atol=1e-12)
    err = ((p * w).sum(-1) - y) ** 2
    source = ((w - truth) ** 2).sum(-1)
    return {
        "early": float(err[:, :, :8].mean()),
        "wrong": float(err[:, 3, :8].mean()),
        "novel": float(err[novel, :, :8].mean()),
        "sixteen": float(err.mean()),
        "trust": float(source[:, :, :8].mean()),
        "byPair": err[:, :, :8].mean((0, 2)).tolist(),
    }


def evaluate(raw, features, i, held):
    p, original, base = decode(raw[i])
    _, _, train = decode(raw[1 - i])
    truth = np.eye(4)[pair.TRUTH][None, :, None, :]
    residual = truth - train
    arms = {"ignore": np.broadcast_to(np.eye(4)[0], base.shape), "dynamic": original, "compatibility": base}
    widths = {}
    for k, x in (("linear", raw), ("quadratic", lm.quadratic(raw)), ("internal", features)):
        widths[k] = 4 * (x.shape[-1] + 1)
        arms[k] = correction(base, ridge(x[1 - i], residual, x[i]))
        if k == "internal":
            arms["off"] = correction(base, ridge(x[1 - i], residual, np.zeros_like(x[i])))
    ref, _, labels, novel = pair.panel(held)
    np.testing.assert_allclose(p, ref[:, :, :16], rtol=0, atol=1e-12)
    table = {k: metrics(p, w, labels[:, :, :16], novel, truth) for k, w in arms.items()}
    expected = task.evaluate(held)["brier"]
    for k, field in (("early", "early"), ("wrong", "wrong"), ("novel", "novelEarly")):
        assert abs(table["compatibility"][k] - expected[field]) < 1e-12
    gain = {k: v["early"] - table["internal"]["early"] for k, v in table.items() if k != "internal"}
    guards = {k: table["compatibility"][k] - table["internal"][k] for k in ("wrong", "novel", "sixteen", "trust")}
    return {
        "scores": table,
        "gain": gain,
        "guards": guards,
        "headParameters": widths,
        "pass": min(gain.values()) >= 0.001 and min(guards.values()) >= 0,
    }


def audit(file, rows, sets):
    proof = b.fresh.read(file)
    name = proof["model"]
    assert name in lm.infer.MODELS
    ref = b.fresh.read(ROOT / f"rtm-autoresearch-751-{name}.json.gz")
    assert proof["input"] == lm.digest(rows) and proof["bridge"] == b.fresh.BRIDGES[674][name][1]
    assert all(proof[k] == ref[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
    ordinary = proof["ordinary"].values()
    clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
    raw = np.asarray([x[1] for x in rows]).reshape(2, 32, 4, 16, 16)
    features = (np.asarray(proof["aligned"]) - np.asarray(proof["anchors"])[0, 16:]).reshape(raw.shape)
    assert np.isfinite(features).all()
    folds = {str(v): evaluate(raw, features, i, sets[str(v)]) for i, v in enumerate(pair.VERSIONS)}
    return {
        "model": name,
        "proof": b.decoder.sha256_file(file),
        "ordinaryPreserved": clean,
        "folds": folds,
        "advance": clean and all(v["pass"] for v in folds.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("files", type=Path, nargs=2)
    args = parser.parse_args()
    sets = pair.read()
    reference = json.loads((ROOT / "rtm-autoresearch-815-compatibility.json").read_bytes())
    assert b.decoder.sha256_file(args.inputs) == reference["inputs816"]
    rows = task.rows(sets)
    assert b.fresh.read(args.inputs) == {"rows": rows}
    reports = [audit(f, rows, sets) for f in args.files]
    assert sorted(x["model"] for x in reports) == sorted(lm.infer.MODELS)
    b.decoder.print_report(
        {
            "run": 816,
            "newTargets": 0,
            "targetCount": 1024,
            "inputs": lm.digest(rows),
            "reports": reports,
            "advance": all(x["advance"] for x in reports),
        }
    )
