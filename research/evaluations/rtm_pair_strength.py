"""R881. Best possible decisions if only the strength of recent checks may change."""

import numpy as np
import rtm_pair_worlds as worlds
import torch


def forecast(x, alpha):
    shape = x.shape[:-1]
    joints = 2 * x.reshape(*shape, 2, 2, 2, 2)
    weights = joints.sum((-1, -2))
    q = joints[..., 1].sum(-1) / weights
    np.testing.assert_allclose(q[..., 0, :], q[..., 1, :], atol=1e-12, rtol=0)
    odds = np.log(weights[..., 1]) - np.log(weights[..., 0])
    value = odds[..., 0] + alpha * (odds[..., 1] - odds[..., 0])
    prob = np.exp(-np.logaddexp(0, -value))
    return q[..., 0, 0] + prob * (q[..., 0, 1] - q[..., 0, 0])


def assess(x, y):
    assert np.isin(y, [0, 1]).all()
    old, full, doubled = [forecast(x, i) for i in range(3)]
    for offset, v in ((0, old), (8, full)):
        np.testing.assert_allclose(2 * x[..., offset + 1 : offset + 8 : 2].sum(-1), v, atol=1e-12, rtol=0)
    loss = (full - y) ** 2
    result = {}
    for tag, right in (("defer", full), ("amplify", doubled)):
        nearest = np.clip(y, np.minimum(old, right), np.maximum(old, right))
        optimum = (nearest - y) ** 2
        np.testing.assert_allclose(optimum, np.minimum((old - y) ** 2, (right - y) ** 2), rtol=0, atol=1e-12)
        assert np.all(optimum <= loss + 1e-12)
        gain = float((loss - optimum).mean())
        result[tag] = {
            "oracleGain": gain,
            "belowGate": gain < 0.001,
            "range": float(np.abs(old - right).mean()),
            "brier": float(optimum.mean()),
        }
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    x, y = worlds.data()[-2:]
    panels = {tag: assess(x[i], y[i]) for i, tag in enumerate(("827", "848"))}
    worlds.b.decoder.print_report(
        {"run": 881, "newTargets": 0, "heldTargets": 2048, "simulated": True, "usesHeldLabels": True, "panels": panels}
    )
