"""R1355–56. Hindsight bounds with weights held until the next observed check."""

import json
from itertools import pairwise

import numpy as np
import rtm_age_reassess as replay
import rtm_trust_live_corners_limit as prior
import torch

study, b = prior.study, prior.b
root = study.t.root


def reorder(x):
    assert x.shape[0] == 192 and x.ndim == 2
    a = x[:128].reshape(2, 2, 4, 8, -1).transpose(0, 2, 3, 1, 4)
    return np.concatenate([a.reshape(128, -1), x[128:]])


def recover(models):
    path = replay.replay.PATH
    assert b.decoder.sha256_file(path) == replay.EVAL
    with np.load(path, allow_pickle=False) as raw:
        assert str(raw["source"]) == replay.score.SOURCE
        steps = raw["steps"]
        full = reorder(raw["p"][:, -1])
    assert steps.shape == (192, 8)
    error = {}
    for m, data in models.items():
        off = np.asarray(data["corners"])[:, 0].reshape(192, 64)
        error[m] = float(abs(full - off).max())
        assert error[m] < 1e-10
    checks = []
    for j, ((i, g), args) in enumerate(replay.cases(range(20))):
        assert j == (8 * i if i < 16 else 128 + 16 * (i - 16)) + g
        rows, ledger = args[2:4]
        np.testing.assert_array_equal(sorted(ledger), steps[j])
        observed = [t for t, row in enumerate(rows) if row[3] is not None]
        assert len(observed) == 32 and set(ledger).issubset(observed)
        checks.append(observed)
    return {"recheck": reorder(steps), "observed": reorder(np.asarray(checks))}, error


def best(x, y):
    loss = ((x - y[:, None]) ** 2).mean(0)
    hard = float(loss.min())
    if len(y) == 1:
        assert y[0] in (0, 1)
        w, soft, gap = np.eye(4)[loss.argmin()], hard, 0.0
    else:
        w, soft, gap = prior.solve(x, y)
    assert soft <= hard + 1e-12
    return hard, soft, gap, w


def interval_fit(x, y, starts):
    n = len(y)
    assert x.shape == (n, 4) and n > 0 and np.isin(y, [0, 1]).all()
    assert x.min() >= 0 and x.max() <= 1
    assert all(0 <= t < n for t in starts) and np.all(np.diff(starts) > 0)
    cuts = sorted({0, *map(int, starts), n})
    weights = []
    costs = np.zeros(3)
    for s, e in pairwise(cuts):
        hard, soft, gap, w = best(x[s:e], y[s:e])
        weights.append(w.tolist())
        costs += (e - s) * np.array([hard, soft, gap]) / n
    full = np.repeat(weights, np.diff(cuts), axis=0)
    assert full.min() >= 0 and np.max(abs(full.sum(1) - 1)) < 1e-12
    assert abs((((x * full).sum(1) - y) ** 2).mean() - costs[1]) < 1e-12
    return costs, weights


def panel(x, y, steps, ref, free):
    x, y = x.reshape(-1, 64, 4), y.reshape(-1, 64)
    out = {}
    prev = np.ones((len(y), 2))
    for label, locations in steps.items():
        histories = [
            interval_fit(a, c, t) for a, c, t in zip(x, y, locations, strict=True)
        ]
        values = np.stack([v for v, _ in histories])
        assert np.all(values[:, :2] <= prev + 1e-10)
        prev = values[:, :2]
        hard, soft, gap = map(float, values.mean(0))
        assert free <= soft + 1e-12
        upper = ref - soft + gap + 1e-12
        out[label] = {
            "hard": hard,
            "soft": soft,
            "gap": gap,
            "hardGain": ref - hard,
            "upper": upper,
            "below": upper < 0.0005,
            "perHistory": values.tolist(),
            "weights": [w for _, w in histories],
        }
    return out


def report():
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == prior.LOCK and doc["order"] == list(study.KEYS)
    steps, error = recover(doc["models"])
    bound = json.loads((root / "rtm-autoresearch-1339-limit.json").read_bytes())
    assert bound["predictions"] == prior.LOCK
    inputs = study.t.s.score.controls()
    panels = {}
    for k, sl in (("pairs", slice(0, 128)), ("mixed", slice(128, None))):
        _, y, _ = inputs[k]
        base = bound["panels"][k]
        rows = {}
        for m, data in doc["models"].items():
            x = np.asarray(data["corners"]).reshape(-1, 64, 4)[sl]
            free = base["models"][m]["free"]["loss"]
            assert abs(((x - y.reshape(-1, 64, 1)) ** 2).min(-1).mean() - free) < 1e-12
            rows[m] = panel(
                x, y, {p: v[sl] for p, v in steps.items()}, base["brier"], free
            )
        panels[k] = {"best": base["best"], "brier": base["brier"], "models": rows}
    return {
        "run": [1355, 1356],
        "eligible": False,
        "newTargets": 0,
        "heldTargets": 12288,
        "source": prior.LOCK,
        "replay": replay.EVAL,
        "maxError": error,
        "steps": {k: v.tolist() for k, v in steps.items()},
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
