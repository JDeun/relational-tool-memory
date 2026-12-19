"""R1990. Decompose linked correction gains on the same development histories."""

import json

import numpy as np
import rtm_carry_delivery_channel as channel
import torch

study = channel.study
trial = channel.prev.trial
sha = study.study.tree.sha


def report():
    ref = channel.PATH.with_name("rtm-autoresearch-1986-propagation.json")
    assert (
        sha(ref) == "0777b50d2148b4d9df22c46083304400ef38e80e427f7868c2a4e84808cf4a4b"
    )
    assert (
        sha(channel.PATH)
        == "881526afe372b054cc3f9bda4568b7e5095c7311e428ad4dda0873c7d77e5c0e"
    )
    prev = json.loads(ref.read_text())
    record, base, p, solo, mid, choices = channel.prepare()
    channel.verify(record)
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    mask = trial.masks(base, matched, phase, novel)["all"]
    paired = trial.prior.prev.paired
    draws = paired.draws()
    prob = trial.scenarios()
    results = []
    for i, target in enumerate(y.reshape(-1, 64)):
        a, flag = study.forecasts(base, p, solo, i, choices)
        b, check = study.forecasts(base, p, mid, i, choices)
        np.testing.assert_array_equal(flag, check)
        np.testing.assert_array_equal(a[[0, 2]], b[[0, 2]])
        pred = np.stack([a[1], b[1], a[0]])
        results.append(
            np.einsum("ci,ait->cat", prob, (pred - target) ** 2, optimize=True)
        )
    values = np.stack(results, axis=2).reshape(8, 3, 3, 128, 64)

    def effect(x):
        return paired.estimate(x, draws, mask)

    rows = {}
    gains = {}
    for name, (local, middle, joint) in zip(trial.CASES, values, strict=True):
        first = local - middle
        second = middle - joint
        gains[name] = (first, second)
        expected = prev["rows"][name]
        np.testing.assert_allclose(
            [local.mean(), joint.mean()],
            [expected["local"], expected["joint"]],
            atol=1e-12,
            rtol=0,
        )
        total = effect(first + second)
        np.testing.assert_allclose(
            total["bounds"], expected["gain"]["all"]["bounds"], atol=1e-12, rtol=0
        )
        rows[name] = {
            "middle": float(middle.mean()),
            "channel": effect(first),
            "dependence": effect(second),
            "total": total,
        }
    channelDelta, dependenceDelta = np.subtract(gains["persistent"], gains["iid20"])
    diff = effect(dependenceDelta - channelDelta)
    return {
        "run": 1990,
        "source": sha(channel.PATH),
        "reference": sha(ref),
        "development": True,
        "newTargets": 0,
        "cases": rows,
        "channelDelta": effect(channelDelta),
        "dependenceDelta": effect(dependenceDelta),
        "difference": diff,
        "predictionMet": diff["bounds"][0] > 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
