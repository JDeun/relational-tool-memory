"""R5178. Per-request perfect-information upper bounds for each timing mask."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_elapsed as elapsed
import rtm_carry_online_budget_gate_phasefit as phasefit
import torch

REG = "f668acf6f03c473db5ffe71bf65599350a65d645"
LOCK = "a6f6ca8e853e166de13a57ef04c57fe5def629d3b71a1b40551a3bb318da88bf"
t = elapsed.basis.t
TOL = phasefit.TOL
ACTIONS = ("retain", *elapsed.data.base.ACTIONS[1:], "oracle")
STAGES = ("beforeObservation", "observed", "reread")


def bound(doc, truth, masks, values, reply, j, keys):
    h, f, k, _, d, err = elapsed.data.base.events(doc, values, reply, j)
    assert err < 1e-8
    steps = doc["steps"][h]
    due = steps[:, 5] + 2
    seen = ((steps > due[:, None]) & (steps <= k[:, None])).any(1)
    fresh = (steps[:, 6] > due) & (steps[:, 6] <= k)
    stage = seen.astype(int) + fresh.astype(int)
    assert not (fresh & ~seen).any()
    assert (stage == elapsed.data.clock(doc, reply, j)[0][h, f, k, 2:4].sum(1)).all()
    y = truth[h, k]
    p = doc["one"][j, h, f, k]
    forecast = p[:, None] + np.column_stack((np.zeros_like(p), d[:, 1:]))
    assert np.isin(y, [0, 1]).all() and forecast.shape == (len(p), 6)
    loss = (forecast - y[:, None]) ** 2
    optimum = np.clip(y, forecast.min(1), forecast.max(1))
    best = (optimum - y) ** 2
    error = float(abs(loss.min(1) - best).max())
    assert error < 1e-12
    gains = loss[:, :1] - np.column_stack((loss, best))
    assert (gains[:, -1, None] + 1e-12 >= gains).all()
    sums = np.zeros((24, 3, len(ACTIONS)))
    for i, env in enumerate(elapsed.s.old.ENVS):
        for name, mask in masks.items():
            loc = keys.index(f"{env}/{elapsed.s.old.forecast.SCHEDULES[j]}/{name}")
            w = (
                doc["prob"][j, h, f]
                * mask[h, k]
                * (h // 128 == i)
                / mask[128 * i : 128 * (i + 1)].sum()
            )
            np.add.at(sums[loc], stage, gains * w[:, None])
    return sums, np.bincount(stage, minlength=3), error


def combinations(means, main, base):
    fixed, odds = means[:, :, 4].sum(1), means[:, :, 5].sum(1)
    results = []
    for mask in range(8):
        active = np.array([bool(mask & 1 << i) for i in range(3)])
        score = np.where(active, means[:, :, 6], means[:, :, base]).sum(1)
        failures = np.flatnonzero((~main) & (score < -TOL))
        losses = np.flatnonzero(main & (score <= np.maximum(fixed, odds) + TOL))
        results.append(
            {
                "mask": mask,
                "active": active.tolist(),
                "scores": score.tolist(),
                "failedGuards": failures.tolist(),
                "missedMain": losses.tolist(),
                "worst": float(max(0, -score[~main].min())),
                "average": float(score[main].mean()),
            }
        )
        for index in range(3):
            if active[index]:
                assert (score + 1e-12 >= results[mask ^ (1 << index)]["scores"]).all()
    return results


def report():
    path = t.path("5177-gate-reinforcement.json")
    assert t.sha(path) == LOCK
    ref = json.loads(path.read_text())
    meta, panels = elapsed.confidence.fit.ternary.load()
    original = elapsed.split
    collected = []

    def score(*args):
        collected.append(bound(*args))
        return original(*args)

    with TemporaryDirectory() as folder, patch.object(elapsed, "split", score):
        checks = elapsed.build(Path(folder), meta, panels)
    assert len(collected) == 24
    assert checks == json.loads(t.path("5162-gate-elapsed.json").read_text())["checks"]
    raw = np.stack([r[0] for r in collected]).reshape(12, 2, 24, 3, 7).sum(1)
    means = raw.reshape(3, 4, 24, 3, 7).mean(1).reshape(72, 3, 7)
    keys = ref["keys"]
    assert keys == [f"R{v}/{k}" for v in meta["series"] for k in meta["keys"]]
    main = np.array([key.endswith("/all") for key in keys])
    assert main.sum() == 12
    errors = {}
    for name in ("fixed", "odds"):
        target = ref["results"]["Qwen4388"]["product"]["means"][name]
        errors[name] = float(
            abs(means[:, :, ACTIONS.index(name)].sum(1) - target).max()
        )
    errors["projection"] = max(v[2] for v in collected)
    assert max(errors.values()) < 1e-12
    return {
        "run": 5178,
        "registration": REG,
        "source": LOCK,
        "actions": ACTIONS,
        "stages": STAGES,
        "keys": keys,
        "panels": raw.tolist(),
        "events": [v[1].tolist() for v in collected],
        "errors": errors,
        "means": means.tolist(),
        "results": {
            name: combinations(means, main, ACTIONS.index(name))
            for name in ("retain", "odds")
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
