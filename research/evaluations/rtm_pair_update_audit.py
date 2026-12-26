"""R834. Predict the gain of revealing the other history after the first check."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_update as update
import torch

study, fit, second, ROOT, b = update.study, update.fit, update.second, update.ROOT, update.b


def target():
    train = study.check.tasks()
    values = []
    for key in study.check.VERSIONS:
        t = train[key]
        values.append((t["errors"] - t["losses"]["both"][..., None]).mean(2))
    arc = update.read(825)
    with study.probe.fresh_domains():
        y = study.run.outcomes(arc)[:, None, :8]
    p = arc["sealed"]["predictions"]
    checked = (np.asarray(p["checked"]) - y[..., None]) ** 2
    full = (np.asarray(p["both"]) - y) ** 2
    values.append((checked - full[..., None]).mean(2))
    return np.stack(values)[..., None]


def policy(raw, states, y):
    features = {
        "linear": raw[..., 1, :],
        "quadratic": fit.lm.quadratic(raw[..., 1, :]),
        "pre": fit.lm.quadratic(states["aligned"][..., 0, :]),
        "updated": fit.lm.quadratic(states["aligned"][..., 1, :]),
        "random": fit.lm.quadratic(states["random"][..., 1, :]),
    }
    scores = {k: fit.utility.internal.ridge(x[:4], y, x[4:])[..., 0] for k, x in features.items()}
    x = features["updated"]
    assert x.shape[-1] == 152
    scores["off"] = fit.utility.internal.ridge(x[:4], y, np.zeros_like(x[4:]))[..., 0]
    assert np.ptp(scores["off"]) < 1e-12
    return scores


def evaluate(scores):
    results = [second.evaluate(v, {k: a[i] for k, a in scores.items()}) for i, v in enumerate(update.TEST)]
    table = second.summary(results)["scores"]
    ref = json.loads((ROOT / "rtm-autoresearch-833-second.json").read_bytes())
    for k, old in ref["scores"].items():
        assert abs(old["brier"] - table[k]["brier"]) < 1e-12
    assert abs(table["off"]["brier"] - table["uniform"]["brier"]) < 1e-12
    blocks = np.stack([r["uncertainty"] - r["updated"] for r, _, _ in results]).reshape(4, 4, 8, -1).mean((2, 3))
    bounds = second.audit.bootstrap(blocks)
    gain = {
        k: v["brier"] - table["updated"]["brier"] for k, v in table.items() if k not in ("both", "first", "updated")
    }
    assert abs(gain["uncertainty"] - blocks.mean()) < 1e-12
    passed = (
        min(gain.values()) >= 0.0005 and bounds[0] > 0 and table["uncertainty"]["novel"] >= table["updated"]["novel"]
    )
    return {
        "brier": {k: v["brier"] for k, v in table.items()},
        "novel": {k: v["novel"] for k, v in table.items()},
        "gain": gain,
        "byFamily": blocks.mean(1).tolist(),
        "bounds": bounds,
        "pass": passed,
    }


def model(path, rows, raw, y):
    proof = b.fresh.read(path)
    name = proof["model"]
    assert name in fit.lm.infer.MODELS and proof["input"] == study.digest(rows)
    ref = b.fresh.read(ROOT / f"rtm-autoresearch-816-{name}.json.gz")
    assert all(proof[k] == ref[k] for k in ("bridge", "report", "public", "geometry", "calibration"))
    clean = sum(v["cases"] for v in proof["ordinary"].values()) == 612 and all(
        v["maxLogitDelta"] == 0 for v in proof["ordinary"].values()
    )
    scores = policy(raw, fit.states(proof, raw.shape), y)
    report = evaluate(scores)
    return name, report | {
        "ordinaryPreserved": clean,
        "advance": clean and report["pass"],
        "sha256": b.decoder.sha256_file(path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("proofs", type=Path, nargs=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = b.fresh.read(args.inputs)["rows"]
    np.testing.assert_allclose([r[1] for r in rows], [r[1] for r in update.inputs()], rtol=0, atol=1e-12)
    assert all(r[0] == 0 and r[2] == 0.5 for r in rows)
    raw = np.array([r[1] for r in rows]).reshape(update.SHAPE)
    y = target()
    reports = dict(model(path, rows, raw, y) for path in args.proofs)
    assert sorted(reports) == sorted(fit.lm.infer.MODELS)
    b.decoder.print_report(
        {
            "run": 834,
            "newTargets": 0,
            "inputs": study.digest(rows),
            "models": reports,
            "advance": all(v["advance"] for v in reports.values()),
        }
    )
