"""R973. Transfer the frozen correction beyond paired environments with guaranteed change."""

import json

import numpy as np
import rtm_retention_stability as study
import torch

direct, prior, trial, b = study.direct, study.model.prior, study.trial, study.b
DIGEST = "e38fec0697defcb9c5e222237e3174fb28ff8499c861a4798d83967805e86cac"


def paired(data):
    key, (pair, phase, y, reference) = prior.load_data()
    assert key == data["dev"]
    predictions = {
        "apply": np.concatenate(
            [pair[1].sum(-1), reference[..., 1:2, :].swapaxes(-1, -2)], -1
        )
    }
    for name in study.METHODS:
        predictions[name] = (
            np.asarray(data["outputs"][name]["dev"])
            .reshape(2, 2, 4, 8, 64, 4)
            .transpose(0, 2, 3, 1, 4, 5)
        )
    labels = np.eye(3)[np.where(phase < 3, phase, 0)]
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    results = {}
    for kind in ("cause", "target"):
        loss = {
            k: ((x[..., :3] - labels) ** 2).sum(-1)
            if kind == "cause"
            else (x[..., 3] - y) ** 2
            for k, x in predictions.items()
        }
        results[kind] = {
            k: prior.score.contrasts(v - loss["history"], phase, indices)
            for k, v in loss.items()
            if k != "history"
        }
    assert data["run"] in (973, 974, 975)
    if data["run"] == 973:
        old = json.loads(
            (trial.root / "rtm-autoresearch-972-temporal.json").read_bytes()
        )
        for kind, rows in results.items():
            for k in ("apply", "current"):
                assert rows[k] == old["results"][kind][k]
    primary = results["target"]
    passed = all(
        prior.score.uniform(v["all"]) and v["all"]["gain"] >= 0.0005
        for v in primary.values()
    )
    passed = (
        passed
        and primary["apply"]["rule"]["bounds"][0] > 0
        and all(
            primary["apply"][k]["gain"] >= 0
            for k in ("fault", "ruleReturn", "faultReturn")
        )
    )
    return results | {"pass": passed}


def transfer(data):
    _, joint, t, y, phase, novel = direct.load()
    base = joint[..., 1].sum(-1)
    methods = {"apply": base}
    for name in study.METHODS:
        record = data["outputs"][name]
        p = np.asarray(record["transfer"])
        assert p.shape == base.shape and 0 <= p.min() <= p.max() <= 1
        methods[name] = np.where(t[..., None], p, base)
    losses = {k: (v - y) ** 2 for k, v in methods.items()}
    delta = losses["apply"] - losses["history"]
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )
    panels = {}
    for i, k in enumerate(direct.phases.IDS):
        stable = (phase[i] == 0).all(-1)
        assert stable.sum() == 64 and t[i, stable].sum() == 32
        changes = {
            n: float((v[i] - losses["history"][i]).mean())
            for n, v in losses.items()
            if n != "history"
        }
        bounds = np.quantile(
            delta[i].reshape(4, 4, -1).mean(-1)[indices].mean((1, 2)), [0.025, 0.975]
        ).tolist()
        regions = {
            "stable": float(delta[i, stable & t[i]].mean()),
            "novel": float(delta[i, novel[i]].mean()),
        }
        for j, name in enumerate(direct.phases.NAMES[1:], 1):
            regions[name] = float(delta[i][(phase[i] == j) & t[i, :, None]].mean())
        passed = (
            min(changes.values()) >= 0.0005
            and bounds[0] > 0
            and all(
                regions[n] >= 0
                for n in ("stable", "novel", "returnedRule", "returnedInspection")
            )
        )
        panels[k] = {
            "pass": passed,
            "gains": changes,
            "bounds": bounds,
            "regions": regions,
            "brier": {n: float(v[i].mean()) for n, v in losses.items()},
        }
    return panels


def report():
    data = b.fresh.read(study.path)
    assert trial.trial.digest(data) == DIGEST and data["transfer"] == direct.DIGEST
    dev = paired(data)
    panels = transfer(data)
    return {
        "run": 973,
        "newTargets": 0,
        "inputs": DIGEST,
        "dev": dev,
        "panels": panels,
        "pass": dev["pass"] and all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
