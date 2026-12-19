"""R917. Isolate persistent effects of preceding observations and certify local mixing limits."""

import json

import numpy as np
import rtm_cause_reliability_score as prior
import torch

ROOT, b, trial = prior.ROOT, prior.b, prior.trial


def ages(step, length=64):
    axis = np.arange(length)
    last = np.where(step[..., None] <= axis, step[..., None], -1).max(-2)
    return np.where(last < 0, -1, axis - last)


def ceiling(p, q, y):
    assert (
        np.isin(y, (0, 1)).all()
        and min(p.min(), q.min()) >= 0
        and max(p.max(), q.max()) <= 1
    )
    best = np.where(y == 1, np.maximum(p, q), np.minimum(p, q))
    optimum = (best - y) ** 2
    np.testing.assert_array_equal(optimum, np.minimum((p - y) ** 2, (q - y) ** 2))
    return (p - y) ** 2 - optimum


def read(v, score):
    raw = b.fresh.read(ROOT / f"rtm-autoresearch-{v}-inputs.json.gz")
    doc = json.loads((ROOT / f"rtm-autoresearch-{score}.json").read_bytes())
    assert trial.digest(raw) == doc["inputs"]
    return np.asarray([s["rows"] for s in raw["sets"]]), doc


def report():
    local, record = read(913, "914-local")
    full, old = read(915, "915-reliability")
    step, current = prior.local(local.reshape(3, 128, 8, 9))
    pred, _ = prior.full(full.reshape(3, 128, 64, 4, 7))
    _, _, y, _, _, _ = prior.experiment.checks.geometry.inputs()
    age = ages(step)
    assert (age == 0).sum() == 3072 and (age != 0).sum() == 21504
    at = np.take_along_axis(y, step, -1)
    np.testing.assert_allclose(
        np.take_along_axis(pred["one"], step, -1), current["one"], atol=1e-10, rtol=0
    )
    gain = (pred["ignore"] - y) ** 2 - (pred["one"] - y) ** 2
    assert np.abs(gain[age < 0]).max() < 1e-10
    groups = {
        "before": age < 0,
        "now": age == 0,
        "next4": (age > 0) & (age <= 4),
        "next5to16": (age > 4) & (age <= 16),
        "later": age > 16,
    }
    assert (sum(groups.values()) == 1).all()
    rows = {}
    for i, k in enumerate(prior.phases.IDS):
        delta = (current["one"][i] - at[i]) ** 2 - (current["five"][i] - at[i]) ** 2
        immediate = float(delta.sum() / y[i].size)
        np.testing.assert_allclose(
            immediate,
            record["vsOne"]["five"]["panels"][k]["gain"] / 8,
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            gain[i].mean(),
            -old["vsOne"]["ignore"]["panels"][k]["gain"],
            atol=1e-12,
            rtol=0,
        )
        ideal = {
            j: float(ceiling(current["one"][i], current[j][i], at[i]).sum() / y[i].size)
            for j in ("five", "ignore")
        }
        assert (
            ideal["five"] >= max(immediate, 0) - 1e-12
            and ideal["ignore"] >= ideal["five"] - 1e-12
        )
        carry = gain[i][age[i] != 0].reshape(128, 56)
        rows[k] = {
            "limitedUpper": ideal,
            "immediateGain": immediate,
            "unconfirmed": prior.summary.compare(carry),
            "byAge": {
                name: {
                    "n": int(m[i].sum()),
                    "gain": float(gain[i][m[i]].mean()) if m[i].any() else None,
                }
                for name, m in groups.items()
            },
        }
    return {
        "run": 917,
        "newTargets": 0,
        "heldTargets": y.size,
        "usesTargetForUpperOnly": True,
        "panels": rows,
        "closeLimited": any(v["limitedUpper"]["five"] < 0.0005 for v in rows.values()),
        "persistentPass": all(v["unconfirmed"]["pass"] for v in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
