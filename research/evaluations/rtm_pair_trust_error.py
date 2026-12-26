"""R891. Split the empirical Brier gain from weighting a disputed historical record."""

import json

import numpy as np
import rtm_pair_blind_replay as replay
import torch

trial, b = replay.trial, replay.b
names = ("827", "848", "886")


def data():
    s, key = trial.published()
    y, _, hashes = replay.outcomes(s, key)
    sealed = json.loads((trial.ROOT / "rtm-autoresearch-886-blind.json").read_bytes())
    assert sealed["commitment"] == key and hashes == sealed["outcomes"]
    _, truth, _, _, old, labels = trial.choice.worlds.data()
    np.testing.assert_array_equal(truth, trial.choice.verify())
    latest = np.array([r["x"] for r in s["sets"]]).reshape(128, 8, 16)
    x = np.concatenate([old, latest[None]])
    t = np.concatenate([truth, trial.observations(s)["truth"][None]])
    target = np.concatenate([labels, y[None]])
    assert x.shape == (3, 128, 8, 16) and t.shape == (3, 128) and target.shape == (3, 128, 8)
    return x, t, target


def terms(r, off, on, truth, y):
    d = on - off
    checked = off + truth * d
    mix = off + r * d
    rows = {
        "expected": (r * d) ** 2,
        "provenance": 2 * r * (truth - r) * d**2,
        "residual": 2 * r * d * (y - checked),
        "mixVsDrop": (y - off) ** 2 - (y - mix) ** 2,
        "checkVsMix": (y - mix) ** 2 - (y - checked) ** 2,
    }
    rows["difference"] = rows["residual"] - rows["provenance"]
    actual = rows["expected"] + rows["provenance"] + rows["residual"]
    err = float(np.abs(actual - rows["mixVsDrop"]).max())
    assert err <= 1e-12
    return rows, err


def summarize(mask, rows):
    count = mask.reshape(12, 4, 64).sum(-1)
    indices = np.arange(12)[None, :, None], np.random.default_rng(89101).integers(4, size=(50000, 12, 4))
    n = count[indices].sum((1, 2))
    assert np.all(n > 0)
    stats = {}
    for label, values in rows.items():
        total = (mask * values).reshape(12, 4, 64).sum(-1)
        draws = total[indices].sum((1, 2)) / n
        stats[label] = {
            "panels": {k: float(v[m].mean()) for k, m, v in zip(names, mask, values, strict=True)},
            "pooled": float(values[mask].mean()),
            "bounds": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return stats


def report():
    x, t, y = data()
    r, off, on, mixed = trial.choice.decode(x)
    np.testing.assert_allclose(off + r * (on - off), mixed, atol=1e-12, rtol=0)
    mask = (r >= 0.2) & (r <= 0.8)
    assert mask[-1].sum() == 65
    rows, err = terms(r, off, on, t[..., None], y)
    stats = summarize(mask, rows)
    old = json.loads((trial.ROOT / "rtm-autoresearch-890-bands.json").read_bytes())
    np.testing.assert_allclose(
        stats["mixVsDrop"]["panels"]["886"], old["comparisons"]["middleVsDrop"]["mean"], atol=1e-12, rtol=0
    )
    diff = stats["difference"]
    low, high = diff["bounds"]
    priority = "undetermined"
    if max(diff["panels"].values()) < 0 and high < 0:
        priority = "outcome"
    if min(diff["panels"].values()) > 0 and low > 0:
        priority = "provenance"
    return {
        "run": 891,
        "heldTargets": 3072,
        "newTargets": 0,
        "simulatedNotices": True,
        "maxError": err,
        "middle": mask.sum((1, 2)).tolist(),
        "environments": mask.any(-1).sum(-1).tolist(),
        "terms": stats,
        "priority": priority,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
