"""R880. Reopen signed receipts when the internal update disagrees with the direct forecast."""

import json

import numpy as np
import rtm_pair_recheck as selection
import rtm_pair_worlds as worlds
import torch

periods = worlds.periods
signed, b, ROOT = periods.signed, periods.b, periods.ROOT
MODELS = signed.trial.MODELS


def verify():
    s, _ = signed.published()
    study = signed.study
    g = np.arange(32)
    checked = []
    for i, v in enumerate((*signed.trial.update.TEST, *signed.trial.COHORTS)):
        if v in signed.trial.COHORTS:
            context = signed.trial.active(v)
            sealed = s["entries"][str(v)]
        else:
            context = signed.trial.rep.activate(v)
            sealed = signed.trial.update.read(v)["sealed"]
        with context:
            flags = study.check.receipts(study.probe, sealed)
        h = (g + i + 4) % 4
        a = (g // 4 + i + 4) % 2
        checked.append(flags[g, h, a])
    return np.array(checked).reshape(2, 128)


def decode(x):
    # After marginalizing quality, retain provenance and the target.
    joint = 2 * x[..., 8:].reshape(*x.shape[:-1], 2, 2, 2).sum(-3)
    weights = joint.sum(-1)
    assert np.all(weights > 0)
    off, on = np.moveaxis(joint[..., 1] / weights, -1, 0)
    return weights[..., 1], off, on, joint[..., 1].sum(-1)


def scores(first, predictions):
    r, off, on, base = decode(first)
    prior = 2 * first[..., 1:8:2].sum(-1)
    unc = r * (1 - r)
    return {
        "uniform": np.zeros_like(unc),
        "uncertainty": unc,
        "value": unc * (on - off) ** 2,
        "recent": np.abs(prior - base),
        **{k: np.abs(v - predictions["base"]) for k, v in predictions.items() if k != "base"},
    }


def evaluate(x, predictions, truth, y, novel, backbones=MODELS):
    first = scores(x[:, 0], {k: v[:, 0] for k, v in predictions.items()})
    weights = {k: selection.allocate(score.reshape(4, 32)).ravel() for k, score in first.items()}
    for name in backbones:
        np.testing.assert_array_equal(weights[name + "Removed"], weights["uniform"])
    _, off, on, p = decode(x)
    full = np.where(truth[:, None], on, off)
    base = (p - y) ** 2
    effect = (full - y) ** 2 - base
    losses = {k: base + w[:, None] * effect for k, w in weights.items()}
    losses["none"] = base
    brier = {k: float(v.mean()) for k, v in losses.items()}
    models = {}
    for m in backbones:
        gains = {
            k: brier[k] - brier[m]
            for k in ("uniform", "uncertainty", "value", "recent", "linear", "bilinear", m + "Removed")
        }
        blocks = (losses["value"] - losses[m]).reshape(4, 4, -1).mean(-1)
        bounds = selection.audit.bootstrap(blocks)
        unseen = float((losses["value"] - losses[m])[novel].mean())
        no = brier["none"] - brier[m]
        models[m] = {
            "gain": gains,
            "bounds": bounds,
            "novel": unseen,
            "vsNone": no,
            "pass": min(gains.values()) >= 0.0005 and no >= 0.001 and bounds[0] > 0 and unseen >= 0,
        }
    return {"brier": brier, "models": models, "weights": {k: w.tolist() for k, w in weights.items()}}


def report():
    mass, truth, _, _, x, y = worlds.data()
    np.testing.assert_array_equal(verify(), truth)
    off, on = np.moveaxis(mass[..., 1] / mass.sum(-1), -1, 0)
    for a, c in zip(decode(x)[1:3], (off, on), strict=True):
        np.testing.assert_allclose(a, c, atol=1e-12, rtol=0)
    saved = json.loads((ROOT / "rtm-autoresearch-877-periods.json").read_bytes())
    data = b.fresh.read(ROOT / "rtm-autoresearch-877-inputs.json.gz")
    assert signed.digest(data) == saved["inputDigest"]
    pred = periods.audit.controls(data["sets"], symmetric=False)
    for m in MODELS:
        path = ROOT / f"rtm-autoresearch-877-{m}.json.gz"
        assert b.decoder.sha256_file(path) == saved["models"][m]["sha256"]
        proof = b.fresh.read(path)
        assert proof["inputs"] == saved["inputDigest"]
        p = proof["predictions"]
        if "base" in pred:
            np.testing.assert_array_equal(pred["base"], p["base"])
        pred["base"] = np.array(p["base"])
        pred[m] = np.array(p["anchored"])
        pred[m + "Removed"] = np.array(p["removed"])
    archive = b.fresh.read(ROOT / "rtm-autoresearch-840-inputs.json.gz")["sets"][4:]
    novel = np.asarray([r["novel"] for r in archive + signed.published()[0]["batch"]["sets"]], bool).reshape(2, 128)
    panels = {
        tag: evaluate(x[i], {k: v.reshape(2, 128, 8)[i] for k, v in pred.items()}, truth[i], y[i], novel[i])
        for i, tag in enumerate(("827", "848"))
    }
    return {
        "run": 880,
        "newTargets": 0,
        "heldTargets": 2048,
        "verifiedAssignments": 256,
        "checksPerPanel": 32,
        "simulatedNotices": True,
        "panels": panels,
        "pass": all(v["pass"] for p in panels.values() for v in p["models"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
