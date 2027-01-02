"""R2005. Paired action-by-teacher effects and contributions by delivery status."""

import json
import sys

import numpy as np
import rtm_carry_delivery_replay_trial as trial
import torch

prior = trial.prior
train = trial.train
PRIMARY = trial.SEAL.with_name("rtm-autoresearch-2004-replay-trial.json")


def contrasts(cost):
    assert cost.shape[0] == 25
    a = cost[:-1].reshape(4, 6, *cost.shape[1:])
    withdraw = a[0] - a[1]
    replay = a[2] - a[3]
    return withdraw, replay, replay - withdraw


def by_status(sel, loss, paths, w):
    assert sel.shape == loss.shape and sel.min() >= 0 and sel.max() <= 8
    assert not sel[-1].any()
    active = sel != 0
    bit = np.maximum(sel.astype(int) - 1, 0)
    wrong = ((paths[None, :, :, None] >> bit) & 1).astype(bool)
    gain = loss[-1] - loss
    assert not gain[~active].any()
    groups = {}
    for k, mask in (("correct", active & ~wrong), ("wrong", active & wrong)):
        groups[k] = (
            trial.average(gain * mask, w),
            trial.average(mask.astype(float), w),
        )
    np.testing.assert_allclose(
        groups["correct"][0] + groups["wrong"][0],
        trial.average(gain, w),
        rtol=0,
        atol=1e-12,
    )
    return groups


def report(lock):
    assert trial.sha(PRIMARY) == lock
    raw = json.loads(PRIMARY.read_text())
    assert raw["run"] == 2004 and raw["main"] == trial.NAMES[trial.MAIN]
    pred, sel = trial.verified(raw["source"])
    y, masks = trial.evidence()
    loss = (pred - y) ** 2
    del pred
    w = prior.WEIGHTS["mixture"]
    cost = trial.average(loss, w)
    ref = raw["cases"]["mixture"]
    np.testing.assert_allclose(
        cost.mean((1, 2, 3)), [ref["brier"][k] for k in trial.NAMES], rtol=0, atol=1e-12
    )
    draws = prior.paired.draws()

    def effect(delta):
        return prior.paired.estimate(delta, draws, masks["all"])

    withdraw, replay, interaction = contrasts(cost)
    arms = {
        k: {
            "withdraw": effect(withdraw[i]),
            "replay": effect(replay[i]),
            "difference": effect(interaction[i]),
        }
        for i, k in enumerate(train.KINDS)
    }
    differences = {
        name: effect(interaction[0] - interaction[train.KINDS.index(name)])
        for name in ("direct", "mlp")
    }
    passed = all(r["bounds"][0] > 0 for r in differences.values())
    parts = by_status(sel, loss, train.data.sample(384, 199602), w)
    statuses = {}
    for i, name in enumerate(trial.NAMES[:-1]):
        row = {
            kind: {"contribution": effect(g[i]), "rate": float(rate[i].mean())}
            for kind, (g, rate) in parts.items()
        }
        np.testing.assert_allclose(
            sum(v["rate"] for v in row.values()), ref["rate"][name], rtol=0, atol=1e-12
        )
        statuses[name] = row
    return {
        "run": 2005,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "arms": arms,
        "differences": differences,
        "status": statuses,
        "pass": passed,
        "predictionMet": not passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
