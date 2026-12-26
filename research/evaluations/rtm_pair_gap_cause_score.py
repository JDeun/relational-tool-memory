"""R909. Distinguish discounting an experience from conditioning on a known cause."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_gap_full as full
import torch

phases, b, trial = full.phases, full.b, full.trial


def estimates(mass, t, phase):
    checked = np.where(t[..., None, None, None], mass[..., 1, :, :], mass[..., 0, :, :])
    posterior = checked.sum(-1)
    base = checked[..., 1].sum(-1)
    off = mass[..., 0, :, 1].sum(-1)
    np.testing.assert_allclose(posterior.sum(-1), 1, rtol=0, atol=1e-12)
    action = {
        "verified": np.zeros_like(base),
        "half": np.full_like(base, 0.5),
        "rule": posterior[..., 1],
        "inspection": posterior[..., 2],
        "either": posterior[..., 1:].sum(-1),
    }
    pred = {k: base + g * (off - base) for k, g in action.items()}
    for v in pred.values():
        np.testing.assert_array_equal(v[~t], off[~t])
    cause = np.where(phase >= 3, 0, phase)
    probs = np.take_along_axis(checked, cause[..., None, None], axis=-2)[..., 0, :]
    den = probs.sum(-1)
    # Privileged diagnostic only. Known cause may alter the predicted result even if the record is rejected.
    pred["knownCause"] = np.divide(probs[..., 1], den, out=base.copy(), where=den > 0)
    pred["knownRuleHalf"] = np.where(cause == 1, pred["half"], base)
    return pred, posterior, int((den == 0).sum())


def assess(labels, novel, t, masks, pred, ref):
    losses = {k: (v - labels) ** 2 for k, v in pred.items()}
    base = losses["verified"]
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )
    results = {}
    for k, l in losses.items():
        diff = base - l
        by = phases.gain_groups(l, base, t, masks)
        panels = {}
        for i, v in enumerate(phases.IDS):
            direct = ref["panels"][v]["brier"]
            if k in ("verified", "half"):
                np.testing.assert_allclose(l[i].mean(), direct[k], atol=1e-10, rtol=0)
            blocks = diff[i].reshape(4, 4, -1).mean(2)
            bounds = np.quantile(blocks[indices].mean((1, 2)), [0.025, 0.975])
            gain = float(diff[i].mean())
            margin = min(direct.values()) - float(l[i].mean())
            unseen = float(diff[i, novel[i]].mean())
            panels[v] = {
                "brier": float(l[i].mean()),
                "gain": gain,
                "vsBest": margin,
                "bounds": bounds.tolist(),
                "novel": unseen,
            }
        results[k] = {"phases": by, "panels": panels}
        if k == "knownCause":
            results[k]["diagnosticPass"] = all(
                a["gain"] >= 0.001 and a["bounds"][0] > 0 for a in panels.values()
            )
        if k in ("rule", "inspection", "either"):
            protected = min(
                by[v]["matched"]
                for v in ("inspectionFault", "returnedInspection", "returnedRule")
            )
            results[k]["pass"] = (
                by["changedRule"]["matched"] >= 0.001
                and protected >= -0.0005
                and all(
                    a["vsBest"] >= 0.0005 and a["bounds"][0] > 0 and a["novel"] >= 0
                    for a in panels.values()
                )
            )
    return results


def run(path):
    data = b.fresh.read(path)
    x, key = phases.stream(full.PREFIX)
    assert data["inputDigest"] == key and data["run"] == 909
    assert [d["version"] for d in data["sets"]] == list(phases.audit.VERSIONS)
    mass = np.asarray([d["mass"] for d in data["sets"]]).reshape(3, 128, 64, 2, 3, 2)
    assert mass.min() >= 0
    _, off, on, _ = trial.choice.decode(x)
    delta = np.abs(mass[..., 1].sum(-1) - np.stack([off, on], -1))
    assert delta.max() <= 1e-10
    ref = json.loads((full.ROOT / "rtm-autoresearch-908-phases.json").read_bytes())
    t, y, phase, novel, ids = phases.audit.load()
    assert ids == ref["attemptDigest"]
    masks = phases.phase_masks(phase)
    pred, post, fallbacks = estimates(mass, t, phase)
    return {
        "run": 909,
        "heldTargets": y.size,
        "newTargets": 0,
        "attemptDigest": ids,
        "maxConditionalError": float(delta.max()),
        "inputs": trial.digest(data),
        "observedPosteriorOrder": ["stableOrReturned", "rule", "inspection"],
        "matchedPosterior": {
            k: post[m & t[..., None]].mean(0).tolist() for k, m in masks.items()
        },
        "usesTruePhase": ["knownCause", "knownRuleHalf"],
        "knownCauseFallbacks": fallbacks,
        "results": assess(y, novel, t, masks, pred, ref),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    torch.set_num_threads(1)
    b.decoder.print_report(run(parser.parse_args().input))
