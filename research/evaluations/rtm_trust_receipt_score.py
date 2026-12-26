"""R1793. Score single-record transmission reliability in four fixed panels."""

import json
import sys

import numpy as np
import rtm_trust_receipt_head as trial
import torch

data = trial.data
score = data.seal.score


def labels():
    return np.array([1.0, 0.0])[:, None, None]


def loss(p):
    return ((p - labels()) ** 2).mean((0, 2))


def accuracy(p):
    s = (p - 0.5) * (2 * labels() - 1)
    return ((s > 0) + 0.5 * (s == 0)).mean((0, 2))


def compare(d, counts):
    # Two counterfactual deliveries are always part of the same event.
    assert d.shape == (64,)
    grouped = d.reshape(4, 2, 8)
    quantile = np.quantile((counts @ d) / 64, [0.025, 0.975])
    result = {
        "gain": float(d.mean()),
        "bounds": quantile.tolist(),
        "families": grouped.mean((1, 2)).tolist(),
    }
    return result | {"better": bool(score.better(result))}


def grade(values, valid, counts):
    assert valid.shape == (128,) and (valid.reshape(4, 2, 16).sum(2) == 8).all()
    costs = {k: loss(v) for k, v in values.items()}
    acc = {k: accuracy(v) for k, v in values.items()}
    rows = {}
    for k, v in costs.items():
        rows[k] = {
            "brier": float(v[valid].mean()),
            "balancedAccuracy": float(acc[k][valid].mean()),
            "mismatchBrier": float(v[~valid].mean()),
            "mismatchAccuracy": float(acc[k][~valid].mean()),
        }
    vs = {
        k: compare((v - costs["internal"])[valid], counts)
        for k, v in costs.items()
        if k != "internal"
    }
    same = [k for k in vs if k != "weight"]
    return {
        "nHistories": 64,
        "nReceipts": 448,
        "rows": rows,
        "vs": vs,
        "bestControl": min(same, key=lambda k: rows[k]["brier"]),
        "pass": bool(
            all(vs[k]["better"] for k in same)
            and rows["internal"]["mismatchBrier"] <= 0.25
        ),
    }


def report(lock):
    assert data.seal.sha(trial.PATH) == lock and data.seal.sha(data.PATH) == trial.LOCK
    counts = score.draws()
    panels = {}
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(data.PATH, allow_pickle=False) as inp,
    ):
        assert str(f["source"]) == trial.LOCK and tuple(f["names"]) == trial.NAMES
        np.testing.assert_array_equal(f["order"], trial.order())
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        assert f["checks"][:2].max() <= 1e-8 and f["checks"][2:].max() <= 1e-10
        p = f["prob"]
        assert (
            p.shape == (len(trial.NAMES), 2, 2, 256, 7) and 0 <= p.min() <= p.max() <= 1
        )
        for k in ("no_episode", "no_relation", "off"):
            np.testing.assert_allclose(p[trial.NAMES.index(k)], 0.5, rtol=0, atol=1e-10)
        for k in trial.KINDS:
            assert (
                f[k + "Trace"].shape == (448,)
                and np.isfinite(f[k + "Trace"]).all()
                and f[k + "Grad"] > 0
            )
        for i, name in enumerate(("old", "new")):
            z = inp[name]
            x = trial.encode(z)
            for k in ("norm", "direct", "nonlinear"):
                w = torch.from_numpy(f[k + "W"])
                v = torch.cat([trial.predict(None, b, w, k) for b in x.split(128)])
                np.testing.assert_allclose(
                    v.reshape(2, 256, 7), p[trial.NAMES.index(k), i], atol=1e-12, rtol=0
                )
            for timing, start in (("usual", 0), ("shifted", 128)):
                sl = slice(start, start + 128)
                values = {k: p[j, i, :, sl] for j, k in enumerate(trial.NAMES)}
                values["weight"] = inp[name + "Weight"][:, sl]
                panels[name + "_" + timing] = grade(
                    values, inp[name + "Matched"][sl], counts
                )
    return {
        "run": 1793,
        "source": lock,
        "inputs": trial.LOCK,
        "newTargets": 0,
        "outcome": "transmission fidelity",
        "exploratory": True,
        "panels": panels,
        "above70": all(
            v["rows"]["internal"]["balancedAccuracy"] > 0.7 for v in panels.values()
        ),
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), allow_nan=False, sort_keys=True, indent=2))
