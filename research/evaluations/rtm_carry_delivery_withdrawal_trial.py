"""R1998. Matched sampled-path comparison, resampling histories within family."""

import json
import sys

import numpy as np
import rtm_carry_delivery_withdrawal_policy as model
import torch

data = model.data
trial = data.old.study.study.trial
paired = trial.prior.prev.paired
NAMES = (*model.KINDS, "keep")
WEIGHTS = {
    "mixture": data.WEIGHT,
    "original": np.eye(9)[0],
    "iid20": np.eye(9)[1:5].mean(0),
    "persistent": np.eye(9)[5:].mean(0),
    "equal": np.eye(9)[1:].mean(0),
}


def load(lock):
    assert data.sha(model.PATH) == lock and data.sha(data.PATH) == model.LOCK
    with np.load(data.PATH, allow_pickle=False) as f:
        p = f["test_prob"]
        sel = f["test_sel"]
        np.testing.assert_array_equal(f["weight"], data.WEIGHT)
        np.testing.assert_array_equal(f["test_paths"], data.sample(384, 199602))
        np.testing.assert_array_equal(f["paths"], data.sample(128, 199601))
        assert str(f["source"]) == data.LOCK
        assert p.shape == (384, 9, 64, 3) and sel.shape == (384, 9, 64, 2)
        np.testing.assert_array_equal(p[..., 1:] - p[..., :1], f["test_x"][..., 1, 1])
        np.testing.assert_array_equal(sel != 0, p[..., 1:] != p[..., :1])
    with np.load(model.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == model.LOCK and tuple(f["names"]) == model.KINDS
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(
            f["schedule"],
            torch.randperm(
                128, generator=torch.Generator().manual_seed(199701)
            ).numpy(),
        )
        assert f["checks"].shape == (6,) and max(abs(f["checks"])) < 1e-8
        assert np.isfinite(f["loss"]).all()
        s = torch.from_numpy(f["scores"])
        assert s.shape == (6, 384, 9, 64, 2) and s.isfinite().all()
        act = model.choose(torch.from_numpy(p), s).numpy()
        np.testing.assert_array_equal(act, f["choice"])
    act = np.concatenate([act, np.zeros_like(act[:1])])
    pred = np.take_along_axis(p[None], act[..., None], axis=-1)[..., 0]
    assert np.array_equal(act != 0, pred != p[None, ..., 0])
    return p, pred, act


def grade(cost, original, mask, draws):
    assert cost.shape == original.shape == (len(NAMES), 128, 64)

    def effect(d, m):
        count = m.sum(-1)
        n = count.sum()
        if n == 0:
            return {"mean": None, "bounds": None, "n": 0}
        total = (d * m).sum(-1)
        den = draws @ count
        ratios = (draws @ total)[den > 0] / den[den > 0]
        return {
            "mean": float(total.sum() / n),
            "bounds": np.quantile(ratios, [0.025, 0.975]).tolist(),
            "n": int(n),
            "valid": len(ratios),
        }

    gains = {
        k: effect(cost[j] - cost[0], mask["all"]) for j, k in enumerate(NAMES) if j
    }
    safe = {
        k: effect(cost[-1] - cost[0], mask[k]) for k in (*trial.PROTECT, "unmatched")
    }
    raw = effect(original[-1] - original[0], mask["all"])
    gates = {
        "margin": all(r["mean"] >= 0.0005 for r in gains.values()),
        "paired": all(r["bounds"][0] > 0 for r in gains.values()),
        "protected": all(r["n"] and r["mean"] >= 0 for r in safe.values()),
        "original": raw["mean"] >= -0.0005,
    }
    return {
        "gains": gains,
        "protected": safe,
        "raw": raw,
        "gates": gates,
        "pass": all(gates.values()),
    }


def report(lock):
    p, pred, act = load(lock)
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    assert y.shape == (3, 128, 64) and np.isin(y, [0, 1]).all()
    assert data.sha(data.data.study.PATH) == data.data.bound.LOCK
    assert (
        data.sha(data.run.PATH)
        == "8951d4b60c36c5e4ef4f82603c9c31fcc28db1bf92cb0b8c9e27e5e9477f3302"
    )
    with np.load(data.run.PATH, allow_pickle=False) as f:
        steps = f["steps"]
    masks = trial.masks({"steps": steps}, matched, phase, novel)
    masks["unmatched"] = np.broadcast_to(~matched[..., None], y.shape)
    draws = paired.draws()
    labels = y.reshape(384, 1, 64)
    loss = (pred - labels) ** 2
    oracle = ((p - labels[..., None]) ** 2).min(-1)
    assert np.all(oracle <= loss[-1] + 1e-15)
    costs = {}
    cases = {}
    for k, w in WEIGHTS.items():

        def average(a, weight=w):
            return np.einsum("i,ahit->aht", weight, a, optimize=True).reshape(
                len(a), 3, 128, 64
            )

        c = costs[k] = average(loss)
        rate = average((act != 0).astype(float))
        upper = average((loss[-1] - oracle)[None])[0]
        cases[k] = {
            "brier": dict(zip(NAMES, c.mean((1, 2, 3)).tolist(), strict=True)),
            "rate": dict(zip(NAMES, rate.mean((1, 2, 3)).tolist(), strict=True)),
            "upper": upper.mean((1, 2)).tolist(),
            "keepGain": {
                key: paired.estimate(c[-1] - c[j], draws, masks["all"])
                for j, key in enumerate(NAMES[:-1])
            },
        }
    np.testing.assert_allclose(
        costs["mixture"], 0.5 * (costs["original"] + costs["equal"]), rtol=0, atol=1e-12
    )
    panels = []
    for j in range(3):
        panels.append(
            grade(
                costs["mixture"][:, j],
                costs["original"][:, j],
                {k: v[j] for k, v in masks.items()},
                draws[:, j * 128 : (j + 1) * 128],
            )
        )
    return {
        "run": 1998,
        "source": lock,
        "input": model.LOCK,
        "newTargets": 0,
        "development": True,
        "histories": 384,
        "pathsPerHistory": 9,
        "cases": cases,
        "panels": panels,
        "pass": all(r["pass"] for r in panels),
        "predictionMet": any(r["gains"]["keep"]["mean"] > 0 for r in panels)
        and min(r["gains"]["mlp"]["mean"] for r in panels) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False, indent=2))
