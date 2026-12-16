"""R908. Bind the weights and label-free inputs before paired replay and validate early overlap."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_gap_phases as phases
import torch

score, trial, b, ROOT = phases.score, phases.trial, phases.b, phases.ROOT
PREFIX = ROOT / "rtm-autoresearch-908-inputs.json.gz"


def prepare(version):
    x, key = phases.stream(PREFIX)
    ref = json.loads((ROOT / "rtm-autoresearch-908-phases.json").read_bytes())
    assert key == ref["inputDigest"]
    if version == 906:
        x = phases.notice.neutral(x)
    src = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-inputs.json.gz")
    prior = json.loads((ROOT / f"rtm-autoresearch-{version}-gap.json").read_bytes())
    assert trial.digest(src) == prior["inputs"]
    fixed = {}
    for model in score.MODELS:
        path = ROOT / f"rtm-autoresearch-{version}-{model}.json.gz"
        _, checks = score.model(path, prior["inputs"], model, version)
        assert checks == prior["models"][model] and checks["pass"]
        item = b.fresh.read(path)
        fixed[model] = src["bridges"][model] | {
            k: item[k] for k in ("report", "matrix")
        }
    rows = []
    for row, v in zip(src["sets"][4:], x.reshape(12, 32, 64, 16), strict=True):
        np.testing.assert_array_equal(
            v[:, :8].astype("f"), np.asarray(row["x"], dtype="f")
        )
        rows.append({"version": row["version"], "x": v.tolist()})
    return {"sets": rows, "fixed": fixed, "run": 908, "from": version}, prior, ref


def verify(path, model, version, digest):
    doc = b.fresh.read(path)
    assert (doc["run"], doc["model"], doc["from"], doc["inputs"]) == (
        908,
        model,
        version,
        digest,
    )
    raw = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-{model}.json.gz")
    predictions = doc["predictions"]
    assert set(predictions) == {"frozen", "learned", "residual"}
    values, drift = {}, {}
    for k, a in predictions.items():
        v = np.array(a).reshape(3, 128, 64)
        assert np.isfinite(v).all() and np.abs(v).max() <= 1
        if k != "residual":
            assert v.min() >= 0
        old = np.array(raw["predictions"][k]).reshape(3, 128, 8)
        drift[k] = float(np.abs(v[:, :, :8] - old).max())
        values[k] = v
    assert max(drift.values()) <= 1e-6
    np.testing.assert_allclose(
        values["residual"], values["learned"] - values["frozen"], atol=6e-8, rtol=0
    )
    assert not values["residual"][:, :, 0].any()
    return values["residual"].clip(0, 1), {
        "drift": drift,
        "seconds": doc["seconds"],
        "peakBytes": doc["peakBytes"],
        "sha256": b.decoder.sha256_file(path),
    }


def assess(g, y, t, novel, masks, off, base, ref, prior, name):
    g = np.where(t[..., None], g, 0.0)
    pred = base + g * (off - base)
    np.testing.assert_array_equal(pred[~t], off[~t])
    loss = (y - pred) ** 2
    zero = (y - base) ** 2
    gains = phases.gain_groups(loss, zero, t, masks)
    changed = gains["changedRule"]["matched"]
    protected = min(
        gains[k]["matched"]
        for k in ("inspectionFault", "returnedInspection", "returnedRule")
    )
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )
    panels = {}
    for i, k in enumerate(phases.IDS):
        archived = ref["panels"][k]["brier"]
        np.testing.assert_allclose(
            zero[i].mean(), archived["verified"], atol=1e-12, rtol=0
        )
        np.testing.assert_allclose(
            loss[i, :, :8].mean(), prior["panels"][k]["brier"][name], atol=1e-6, rtol=0
        )
        delta = zero[i] - loss[i]
        draws = delta.reshape(4, 4, -1).mean(-1)[indices].mean((1, 2))
        bounds = np.quantile(draws, [0.025, 0.975])
        novel_gain = float(delta[novel[i]].mean())
        margin = min(archived.values()) - float(loss[i].mean())
        panels[k] = {
            "brier": float(loss[i].mean()),
            "vsBest": margin,
            "vsRemoved": float(delta.mean()),
            "bounds": bounds.tolist(),
            "novel": novel_gain,
            "pass": bool(margin >= 0.0005 and bounds[0] > 0 and novel_gain >= 0),
        }
    return {
        "panels": panels,
        "phaseGains": gains,
        "pass": bool(
            changed >= 0.001
            and protected >= -0.0005
            and all(v["pass"] for v in panels.values())
        ),
    }


def report(folder, data, prior, ref):
    x, _ = phases.stream(PREFIX)
    _, off, on, _ = trial.choice.decode(x)
    t, y, phase, novel, ids = phases.audit.load()
    assert ids == ref["attemptDigest"]
    base = np.where(t[..., None], on, off)
    digest = trial.digest(data)
    version = data["from"]
    rows = {}
    for name in score.MODELS:
        g, meta = verify(
            folder / f"r908-{version}-{name}.json.gz", name, version, digest
        )
        rows[name] = meta | assess(
            g, y, t, novel, phases.phase_masks(phase), off, base, ref, prior, name
        )
    return {
        "run": 908,
        "from": version,
        "models": rows,
        "inputs": digest,
        "heldTargets": y.size,
        "newTargets": 0,
        "attemptDigest": ids,
        "pass": all(m["pass"] for m in rows.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, choices=(903, 906), required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, prior, ref = prepare(args.trial)
    if args.output:
        b.fresh.write(args.output, data)
        print(trial.digest(data))
    else:
        b.decoder.print_report(report(args.folder, data, prior, ref))
