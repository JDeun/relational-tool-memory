"""R2000. Bound the learned withdrawal policies under threshold changes and cancellations."""

import json
import sys

import numpy as np
import rtm_carry_delivery_withdrawal_trial as trial
import torch

data = trial.data
sha = data.sha


def threshold(scores, gains):
    assert scores.ndim == gains.ndim == 1 and len(scores) == len(gains)
    if not len(scores):
        return 0.0
    order = np.argsort(-scores, kind="stable")
    values = scores[order]
    ends = np.r_[values[1:] != values[:-1], True]
    return max(0.0, float(gains[order].cumsum()[ends].max()))


def evaluate(p, s, act, y, slots, flips):
    # Every request keeps at least one nonzero move, if any move exists.
    delta = np.abs(p[..., 1:] - p[..., :1])
    score = np.where(delta > 0, 2 * delta * s, -np.inf)
    k = score.argmax(-1)
    best = score.max(-1)
    eligible = np.isfinite(best)
    used = act != 0
    np.testing.assert_array_equal(used, best > 1e-10)
    np.testing.assert_array_equal(k[used] + 1, act[used])
    rid = np.take_along_axis(slots, k[..., None], axis=-1)[..., 0].astype(int)
    assert np.all(rid[eligible] > 0)
    errors = (flips[..., None] >> np.maximum(rid - 1, 0)) & 1
    alt = np.take_along_axis(p, (k + 1)[..., None], axis=-1)[..., 0]
    truth = y[:, None, :]
    g = (
        ((p[..., 0] - truth) ** 2 - (alt - truth) ** 2)
        * data.WEIGHT[None, :, None]
        / (128 * 64)
    )
    assert (g[~eligible] == 0).all()
    ok = float(g[used & (errors == 0)].sum())
    wrong = float(g[used & (errors == 1)].sum())
    actual = float(g[used].sum())
    cap = float(g[eligible].clip(min=0).sum())
    cancel = float(g[used].clip(min=0).sum())
    common = threshold(best[eligible], g[eligible])
    assert abs(ok + wrong - actual) < 1e-13
    assert actual - 1e-13 <= min(cancel, common) <= max(cancel, common) <= cap + 1e-13
    return {
        "actual": actual,
        "correct": ok,
        "wrong": wrong,
        "cancel": cancel,
        "common": common,
        "any": cap,
    }


def report(lock):
    path = trial.model.PATH.with_name("rtm-autoresearch-1998-withdrawal-trial.json")
    assert sha(path) == lock
    prev = json.loads(path.read_text())
    p, _, act = trial.load(prev["source"])
    _, _, _, y, _, _ = trial.trial.prior.prev.source.direct.load()
    with np.load(data.PATH, allow_pickle=False) as f:
        slots = f["test_sel"]
        flips = f["test_paths"]
    with np.load(trial.model.PATH, allow_pickle=False) as f:
        scores = f["scores"]
    rows = {}
    base = prev["cases"]["mixture"]
    for i, name in enumerate(trial.NAMES[:-1]):
        values = []
        for j in range(3):
            a = slice(128 * j, 128 * (j + 1))
            v = evaluate(p[a], scores[i, a], act[i, a], y[j], slots[a], flips[a])
            assert (
                abs(v["actual"] - base["keepGain"][name]["panelSums"][j] / 8192) < 1e-12
            )
            assert v["any"] <= base["upper"][j] + 1e-12
            values.append(v)
        rows[name] = values
    pred = (
        all(min(v[k] for v in rows["internal"]) < 0.0005 for k in ("cancel", "common"))
        and min(v["any"] for v in rows["internal"]) > 0.0005
    )
    return {
        "run": 2000,
        "development": True,
        "source": lock,
        "newTargets": 0,
        "rows": rows,
        "predictionMet": pred,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), allow_nan=False, sort_keys=True, indent=2))
