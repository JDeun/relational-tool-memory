"""R4973. Synthetic clocks and perturbation checks for the conditional readout."""

import json

import numpy as np
import rtm_carry_online_budget_clock_head as head
import rtm_carry_online_budget_clock_head_score as score


def check_clocks():
    steps = np.tile(np.arange(8) * 6, (256, 1))
    steps[:128, 6] = 32
    steps[128:192, 6] = 31
    flips = np.tile(np.r_[0, 1 << np.arange(8)], (256, 1))
    z = np.broadcast_to(np.array([0.25, -0.5])[:, None], (3, 5, 6, 2, 2)).copy()
    z[:, :, 2] = 0
    data = {
        "steps": steps,
        "flips": flips,
        "indices": np.zeros((2, 2, 256, 9), int),
        "signals": z,
    }
    data["indices"][1] = 1
    prob = np.broadcast_to(np.arange(64) / 64, (256, 9, 64))
    flags, count = next(head.evidence(data, 0, prob))
    assert count == 0 and not flags[..., :32].any()
    assert not flags[:, 2].any()
    assert (flags[0, 0, :192, ..., 32:] == np.tanh(0.25)).all()
    assert (flags[0, 0, 192:, ..., 32:36] == np.tanh(0.25)).all()
    assert (flags[0, 0, 192:, ..., 36:] == np.tanh(-0.5)).all()
    assert (flags[0, 6, 192:, 6, 36:] == 0.125).all()
    assert (flags[0, 6, 192:, 5, 36:] == -0.125).all()
    assert (flags[0, 7, :, 6, 32:] == 1).all()
    assert (flags[0, 7, :, 5, 32:] == -1).all()
    prob2 = prob.copy()
    prob2[..., 36:] = 1 - prob2[..., 36:]
    data["signals"][:, :, :2, 1] *= -1
    alt, _ = next(head.evidence(data, 0, prob2))
    np.testing.assert_array_equal(flags[..., :36], alt[..., :36])
    np.testing.assert_array_equal(flags[:, :, :192], alt[:, :, :192])
    assert not np.array_equal(flags, alt)


def check_folds():
    rng = np.random.default_rng(497302)
    data = []
    for i in range(4):
        q = rng.random((24, 64))
        q /= q.sum(-1, keepdims=True)
        z = rng.uniform(-1, 1, (1, 8, 64))
        z[0, 2] = 0
        p = rng.random(64)
        delta = rng.random((2, 64)) - p
        y = rng.integers(0, 2, 64)
        g, _ = head.moment(delta, y - p, z, q)
        data.append(g[0].transpose(1, 0, 2, 3))
    x = np.stack(data)
    keys = [f"{j}/all" if j < 4 else f"{j}/held" for j in range(24)]
    base = score.estimate(x, keys)
    modified = x.copy()
    modified[:, 4:] = x[::-1, 4:]
    modified[2, :4] = x[1, :4]
    tested = score.estimate(modified, keys)
    for m in head.METHODS:
        a = base[m]["crossfit"][2]
        b = tested[m]["crossfit"][2]
        for k in ("lowerEnd", "upperEnd", "trainGain", "fixedTrainGain"):
            assert a[k] == b[k]
        assert a["train"] == [0, 1, 3]
    assert base["internal"]["means"] != tested["internal"]["means"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check_clocks()
    check_folds()
    print(
        json.dumps(
            {"maxError": score.test(), "clocks": True, "separation": True},
            sort_keys=True,
        )
    )
