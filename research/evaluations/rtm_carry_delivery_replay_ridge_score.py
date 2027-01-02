"""R2007. Compare the independently regularized interaction control against each reader."""

import json
import sys

import numpy as np
import rtm_carry_delivery_replay_difference as diff
import rtm_carry_delivery_replay_ridge as ridge
import torch

trial = diff.trial
train = trial.train
LOCK = "18c13415d4a173c48f886f91c7e72e14ad95c42acb85ffac900f923b589711ef"


def restore():
    assert train.sha(ridge.PATH) == LOCK
    preds = []
    with np.load(ridge.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == train.LOCK and str(f["other"]) == train.prior.LOCK
        assert tuple(f["arms"]) == train.ARMS
        np.testing.assert_array_equal(f["grid"], ridge.GRID)
        np.testing.assert_array_equal(
            f["lambda"], ridge.GRID[f["cost"].mean(1).argmin(1)]
        )
        for i, arm in enumerate(train.ARMS):
            x, p = (a.numpy() for a in train.inputs(arm)[4:6])
            s, choice = ridge.predict(x, p, f["weight"][i : i + 1])
            np.testing.assert_array_equal(s[0], f["scores"][i])
            np.testing.assert_array_equal(choice[0], f["choice"][i])
            preds.append(np.take_along_axis(p, choice[0, ..., None], axis=-1)[..., 0])
    return np.stack(preds)


def report(lock):
    assert train.sha(diff.PRIMARY) == lock
    raw = json.loads(diff.PRIMARY.read_text())
    assert raw["run"] == 2004 and raw["main"] == trial.NAMES[trial.MAIN]
    direct = restore()
    pred, _ = trial.verified(raw["source"])
    y, masks = trial.evidence()
    w = trial.prior.WEIGHTS["mixture"]
    draws = trial.prior.paired.draws()
    ridge_cost = trial.average((direct - y) ** 2, w)
    cost = trial.average((pred - y) ** 2, w)
    np.testing.assert_allclose(
        cost.mean((1, 2, 3)),
        [raw["cases"]["mixture"]["brier"][k] for k in trial.NAMES],
        atol=1e-12,
        rtol=0,
    )

    def effect(a):
        return trial.prior.paired.estimate(a, draws, masks["all"])

    rows = {}
    for j, arm in enumerate(train.ARMS):
        internal = cost[trial.NAMES.index(arm + "_internal")]
        other = cost[trial.NAMES.index(arm + "_direct")]
        a = ridge_cost[j]
        rows[arm] = {
            "brier": float(a.mean()),
            "vsKeep": effect(cost[-1] - a),
            "vsDirect": effect(other - a),
            "internalVsRidge": effect(a - internal),
            "sameAsKeep": bool(np.array_equal(direct[j], pred[-1])),
        }
    panels = []
    delta = ridge_cost[-1] - cost[trial.MAIN]
    for i, d in enumerate(delta):
        v = d.mean(-1)
        means = draws[:, 128 * i : 128 * (i + 1)] @ v / 128
        panels.append(
            {
                "mean": float(v.mean()),
                "bounds": np.quantile(means, [0.025, 0.975]).tolist(),
            }
        )
    passed = all(x["mean"] >= 0.0005 and x["bounds"][0] > 0 for x in panels)
    return {
        "run": 2007,
        "source": lock,
        "control": LOCK,
        "newTargets": 0,
        "development": True,
        "rows": rows,
        "panels": panels,
        "pass": passed,
        "predictionMet": not passed,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
