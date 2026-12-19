"""R854–855. Re-estimate only the uninspected binding and preserve the verified support."""

import argparse
import json

import numpy as np
import rtm_pair_update_audit as audit
import torch

study, b, fit, ROOT = audit.study, audit.b, audit.fit, audit.ROOT


def decode(x):
    # Ordered as neither, inspected only, other only, both. Sum over the frozen bit.
    law = 2 * x[..., 8:].reshape(*x.shape[:-1], 2, 2, 2)
    inspected = law.sum((-3, -1))
    np.testing.assert_allclose(inspected, inspected.round(), atol=1e-12, rtol=0)
    joint = law.sum(-2)
    weights = joint.sum(-1)
    assert (weights > 0).all()
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-12, rtol=0)
    off, on = np.moveaxis(joint[..., 1] / weights, -1, 0)
    return weights[..., 1], off, on, inspected[..., 1].round().astype(bool)


def panel(raw):
    r, off, on, observed = decode(raw[..., 1, :])
    flags = []
    for k in study.check.VERSIONS:
        family, source = study.check.sources(k)
        flags.append(study.check.receipts(family, source))
    labels = []
    novel = []
    for v in (825, *audit.update.TEST):
        arc = audit.update.read(v)
        s = arc["sealed"]
        flags.append(np.array(s["flags"], bool))
        if v != 825:
            with audit.second.audit.rep.activate(v):
                labels.append(study.run.outcomes(arc)[:, 0])
            novel.append(s["data"]["novel"])
            np.testing.assert_allclose(
                (off + r * (on - off))[len(flags) - 1],
                np.array(s["predictions"]["checked"])[:, :, 0],
                atol=1e-12,
                rtol=0,
            )
    np.testing.assert_array_equal(observed, flags)
    return r, off, on, np.array(flags)[..., ::-1], np.array(labels)[:, :, None, None], np.array(novel, bool)


def weighted_ridge(train, residual, test, influence):
    x, y = fit.lm.flatten(train), fit.lm.flatten(residual)
    weights = influence.ravel()
    assert np.isfinite(weights).all() and np.all(weights >= 0) and weights.mean() > 0
    w = weights / weights.mean()
    mu, std = x.mean(0), x.std(0)
    std[std < 1e-10] = 1
    z = (x - mu) / std
    intercept = np.average(y, axis=0, weights=w)
    coef = np.linalg.solve(z.T @ (w[:, None] * z) + np.eye(x.shape[1]), z.T @ (w[:, None] * (y - intercept)))
    return intercept + ((test - mu) / std) @ coef


def evaluate(raw, hidden, data, weighted=False):
    r, off, on, truth, y, novel = data
    training = (truth[:4] - r[:4])[..., None]
    x = hidden["aligned"][..., 1, :]
    features = {
        "updated": x,
        "random": hidden["random"][..., 1, :],
        "pre": hidden["aligned"][..., 0, :],
        "linear": raw[..., 1, :],
        "quadratic": fit.lm.quadratic(raw[..., 1, :]),
    }
    weights = {"base": r[4:]}
    for k, z in features.items():

        def predict(values, z=z):
            if weighted:
                influence = (on[:4] - off[:4]) ** 2
                delta = weighted_ridge(z[:4], training, values, influence)[..., 0]
            else:
                delta = fit.utility.internal.ridge(z[:4], training, values)[..., 0]
            return np.clip(r[4:] + delta, 0, 1)

        weights[k] = predict(z[4:])
        if k == "updated":
            weights["zero"] = predict(np.zeros_like(z[4:]))
    pred = {k: off[4:] + v * (on[4:] - off[4:]) for k, v in weights.items()}
    losses = {k: (v - y) ** 2 for k, v in pred.items()}
    trust = {k: float(((v - truth[4:]) ** 2).mean()) for k, v in weights.items()}
    brier = {k: float(v.mean()) for k, v in losses.items()}
    gains = {k: v - brier["updated"] for k, v in brier.items()}
    bounds = audit.second.audit.bootstrap((losses["linear"] - losses["updated"]).reshape(4, 4, -1).mean(-1))
    unseen = float((losses["base"] - losses["updated"])[novel].mean())
    passed = (
        trust["base"] - trust["updated"] >= 0.001
        and min(gains[k] for k in ("base", "linear", "quadratic")) >= 0.0005
        and bounds[0] > 0
        and unseen >= 0
        and min(gains[k] for k in ("zero", "pre", "random")) > 0
    )
    return {"originBrier": trust, "targetBrier": brier, "bounds": bounds, "novelVsBase": unseen, "pass": passed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weighted", action="store_true")
    weighted = parser.parse_args().weighted
    torch.set_num_threads(1)
    rows = b.fresh.read(ROOT / "rtm-autoresearch-834-inputs.json.gz")["rows"]
    ref = json.loads((ROOT / "rtm-autoresearch-834-update.json").read_bytes())
    assert study.digest(rows) == ref["inputs"]
    raw = np.array([r[1] for r in rows]).reshape(audit.update.SHAPE)
    data = panel(raw)
    models = {}
    for name, r in ref["models"].items():
        path = ROOT / f"rtm-autoresearch-834-{name}.json.gz"
        assert r["sha256"] == b.decoder.sha256_file(path) and r["ordinaryPreserved"]
        models[name] = evaluate(raw, fit.states(b.fresh.read(path), raw.shape), data, weighted)
        if weighted:
            prior = json.loads((ROOT / "rtm-autoresearch-854-unchecked.json").read_bytes())["models"][name]
            result = models[name]
            result["vsUnweighted"] = prior["targetBrier"]["updated"] - result["targetBrier"]["updated"]
            result["pass"] = result["pass"] and result["vsUnweighted"] > 0
    b.decoder.print_report(
        {
            "run": 855 if weighted else 854,
            "newTargets": 0,
            "heldTargets": 128,
            "models": models,
            "pass": all(r["pass"] for r in models.values()),
        }
    )
