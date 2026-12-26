"""R908. Paired early, changed and recovery scoring under the frozen input stream."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_gap_coverage as audit
import rtm_pair_gap_notice as notice
import torch

score, trial, b, ROOT = audit.score, audit.trial, audit.b, audit.ROOT
IDS = score.PANELS
NAMES = (
    "stableOrBefore",
    "changedRule",
    "inspectionFault",
    "returnedRule",
    "returnedInspection",
)


def phase_masks(phase):
    masks = {name: phase == i for i, name in enumerate(NAMES)}
    for name in NAMES[1:]:
        masks[name + "First4"] = masks[name] & (masks[name].cumsum(-1) <= 4)
    return masks


def paired(delta, mask, indices):
    n = mask.reshape(12, 4, -1).sum(2)
    z = (delta * mask).reshape(12, 4, -1).sum(2)
    count = n[indices].sum((1, 2))
    assert count.min() > 0
    draws = z[indices].sum((1, 2)) / count
    per = z.reshape(3, -1).sum(1) / n.reshape(3, -1).sum(1)
    return {
        "n": int(n.sum()),
        "gain": float(z.sum() / n.sum()),
        "panels": per.tolist(),
        "bounds": np.quantile(draws, [0.025, 0.975]).tolist(),
    }, draws


def receipt(delta, masks, t):
    indices = (
        np.arange(12)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 12, 4)),
    )
    results, bootstrap = {}, {}
    for k, m in masks.items():
        results[k], bootstrap[k] = paired(delta, m & t[..., None], indices)
    changed = results["changedRule"]
    fault = results["inspectionFault"]
    restored = results["returnedRule"]
    diff = np.asarray(fault["panels"]) - changed["panels"]
    limits = np.quantile(
        bootstrap["inspectionFault"] - bootstrap["changedRule"], [0.025, 0.975]
    )
    return {
        "matched": results,
        "inspectionMinusChanged": {
            "panels": diff.tolist(),
            "bounds": limits.tolist(),
            "gain": fault["gain"] - changed["gain"],
        },
        "pass": bool(
            diff.min() > 0
            and limits[0] > 0
            and min(restored["panels"]) > 0
            and restored["bounds"][0] > 0
        ),
    }


def stream(path):
    archive = b.fresh.read(path)
    assert archive["run"] == 908 and [r["version"] for r in archive["sets"]] == list(
        audit.VERSIONS
    )
    assert all(set(r) == {"x", "version"} for r in archive["sets"])
    x = np.asarray([r["x"] for r in archive["sets"]]).reshape(3, 128, 64, 16)
    assert x.min() >= 0
    np.testing.assert_allclose(x.sum(-1), 1, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(x[..., 1:, :8], x[..., :-1, 8:])
    np.testing.assert_array_equal(x[..., 0, :8], x[..., 0, 8:])
    return x, trial.digest(archive)


def frozen_control(x, version):
    src = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-inputs.json.gz")
    stored = np.asarray([r["x"] for r in src["sets"][4:]]).reshape(3, 128, 8, 16)
    np.testing.assert_array_equal(x[..., :8, :].astype("f"), stored.astype("f"))
    _, controls = score.controls(src)
    return {
        str(version) + "-" + k: notice.readout(x, controls[k]["matrix"], fn)
        for k, fn in (("linear", score.base.linear), ("bilinear", score.base.bilinear))
    }


def gain_groups(loss, reference, t, masks):
    diff = reference - loss
    return {
        k: {
            "all": float(diff[m].mean()),
            "matched": float(diff[m & t[..., None]].mean()),
            "matchedPanels": [
                float(diff[i][m[i] & t[i, :, None]].mean()) for i in range(3)
            ],
        }
        for k, m in masks.items()
    }


def report(path):
    x, key = stream(path)
    other = notice.neutral(x)
    _, off, on, _ = trial.choice.decode(x)
    for v, z in zip((off, on), trial.choice.decode(other)[1:3], strict=True):
        np.testing.assert_allclose(v, z, atol=1e-12, rtol=0)
    gates = frozen_control(x, 903) | frozen_control(other, 906)
    t, y, phase, novel, ids = audit.load()
    ref = json.loads((ROOT / "rtm-autoresearch-907-coverage.json").read_bytes())
    assert ref["attemptDigest"] == ids and ref["all"] == audit.counts(phase, t)
    masks = phase_masks(phase)
    checked = np.where(t[..., None], on, off)
    pred = {"verified": checked, "drop": off, "half": (checked + off) / 2}
    for k, v in gates.items():
        pred[k] = checked + v * (off - checked)
        np.testing.assert_array_equal(pred[k][~t], off[~t])
    loss = {k: (v - y) ** 2 for k, v in pred.items()}
    baseline = loss["verified"]
    receipt_result = receipt(loss["drop"] - baseline, masks, t)
    panels = {
        k: {
            "brier": {name: float(l[i].mean()) for name, l in loss.items()},
            "early": {name: float(l[i, :, :8].mean()) for name, l in loss.items()},
            "novel": {name: float(l[i, novel[i]].mean()) for name, l in loss.items()},
        }
        for i, k in enumerate(IDS)
    }
    return {
        "run": 908,
        "newTargets": 0,
        "heldTargets": y.size,
        "inputDigest": key,
        "attemptDigest": ids,
        "simulatedNotices": True,
        "panels": panels,
        "receipt": receipt_result,
        "gainVsVerified": {
            k: gain_groups(v, baseline, t, masks)
            for k, v in loss.items()
            if k != "verified"
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stream", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().stream))
