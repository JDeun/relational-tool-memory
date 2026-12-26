"""R914–915. Distinguish local reliability corrections from updating the entire history."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_cause_recheck_score as summary
import rtm_cause_reliability as experiment
import torch

b, trial, phases = experiment.b, experiment.trial, summary.phases
ROOT = phases.ROOT
NAMES = ("one", "five", "twelveHalf", "ignore")


def local(rows):
    step, _, p, _, actual = summary.decode(rows)
    q = rows[..., 5:7]
    f = rows[..., 7:9]
    mass = np.stack([q * (1 - f), q * f], axis=-1)
    clean = (0.99 * mass - 0.01 * mass[..., ::-1, :]) / 0.98
    assert clean.min() >= -1e-12
    pred = {}
    for k, r in zip(NAMES, experiment.RATES, strict=True):
        new = (1 - r) * clean + r * clean[..., ::-1, :]
        prob = new[..., 1] / new.sum(-1)
        pred[k] = np.where(rows[..., 2] == 1, prob[..., 1], prob[..., 0])
    np.testing.assert_allclose(pred["ignore"], p, atol=1e-12, rtol=0)
    np.testing.assert_allclose(pred["one"], actual, atol=1e-12, rtol=0)
    return step, pred


def full(rows):
    p = rows[..., 1:6:2].sum(-1)
    pred = {k: p[..., i] for i, k in enumerate(NAMES)}
    log = rows[..., :3, 6]
    likelihood = np.exp(log - log.max(-1, keepdims=True))
    weights = likelihood / likelihood.sum(-1, keepdims=True)
    pred["adaptive"] = (weights * p[..., :3]).sum(-1)
    return pred, weights


def compare(base, value, phase, t, novel, all_steps):
    d = base - value
    panels = {}
    for i, k in enumerate(phases.IDS):
        x = summary.compare(d[i])
        unseen = float(d[i, novel[i]].mean())
        x.update(novel=unseen, brier=float(value[i].mean()))
        x["pass"] = x["pass"] and x["gain"] >= 0.0005 and unseen >= 0
        panels[k] = x
    groups = {
        k: {
            "all": float(d[phase == i].mean()),
            "matched": float(d[(phase == i) & t[..., None]].mean()),
        }
        for i, k in enumerate(phases.NAMES)
    }
    if all_steps:
        safe = groups["inspectionFault"]["matched"] >= -0.005 and all(
            groups[k]["matched"] >= -0.0005
            for k in ("returnedRule", "returnedInspection")
        )
    else:
        safe = groups["inspectionFault"]["all"] >= -0.005
    return {
        "panels": panels,
        "groups": groups,
        "pass": safe and all(s["pass"] for s in panels.values()),
    }


def run(path):
    mass, t, y, phase, novel, ref = experiment.checks.geometry.inputs()
    base = np.where(
        t[..., None], mass[..., 1, :, 1].sum(-1), mass[..., 0, :, 1].sum(-1)
    )
    source = b.fresh.read(path)
    assert source["inputs"] == ref["inputs"]
    assert [r["version"] for r in source["sets"]] == list(experiment.audit.VERSIONS)
    is_full = source["run"] == 915
    key = trial.digest(source)
    extra = {}
    arr = np.array([r["rows"] for r in source["sets"]])
    if is_full:
        assert source["rates"] == list(experiment.RATES)
        pred, weights = full(arr.reshape(3, 128, 64, 4, 7))
        extra["meanFinalWeights"] = weights[..., -1, :].mean((0, 1)).tolist()
    else:
        assert (
            source["run"] == 913
            and key
            == json.loads((ROOT / "rtm-autoresearch-913-recheck.json").read_bytes())[
                "inputDigest"
            ]
        )
        step, pred = local(arr.reshape(3, 128, 8, 9))
        base, y, phase = [np.take_along_axis(v, step, -1) for v in (base, y, phase)]
    np.testing.assert_allclose(pred["one"], base, atol=1e-10, rtol=0)
    losses = {k: (v - y) ** 2 for k, v in pred.items()}
    comparisons = {
        k: compare(losses["one"], v, phase, t, novel, is_full)
        for k, v in losses.items()
        if k != "one"
    }
    if is_full:
        extra["adaptiveVsFive"] = compare(
            losses["five"], losses["adaptive"], phase, t, novel, True
        )
        extra["adaptivePass"] = (
            extra["adaptiveVsFive"]["pass"] and comparisons["adaptive"]["pass"]
        )
    return {
        "run": 915 if is_full else 914,
        "inputs": key,
        "heldTargets": y.size,
        "newTargets": 0,
        "baseline": losses["one"].mean((1, 2)).tolist(),
        "vsOne": comparisons,
        "pass": comparisons["five"]["pass"],
        **extra,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(run(parser.parse_args().input))
