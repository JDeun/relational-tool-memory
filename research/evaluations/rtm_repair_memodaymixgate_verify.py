"""R9236. Check each endpoint mixture, control, timing ratio and interval."""

import numpy as np
import rtm_repair_memodaymixgate_measure as m

eq = np.testing.assert_array_equal


def validate(policy, prob, raw, score):
    rng = np.random.default_rng(923401)
    h = rng.permutation(64)[:24]
    j = rng.integers(0, 64, 24)
    eq(raw["points"].T, np.stack((h, np.arange(24) % 4, j)))
    order = np.random.default_rng(923402)
    eq(raw["order"], np.stack([order.permutation(5) for _ in range(24)]))
    actual = raw["scores"]
    if actual.shape != (24, 5, 2, 64, 4) or not np.isfinite(actual).all():
        raise ValueError("Invalid mixture scores")
    peak = np.zeros(5)
    wrong = np.zeros(5, int)
    for i, (history, regime, index) in enumerate(raw["points"]):
        p = prob[history, regime, index, 1].repeat(2)[:, None]
        for arm, k in enumerate((0, 0, 0, 4, 4)):
            a, b = policy[0, k]
            expect = np.stack([(1 - p) * a + p * b, (1 - p) * b + p * a])
            peak[arm] = max(peak[arm], np.abs(expect - actual[i, arm]).max())
            wrong[arm] += np.count_nonzero((expect > 0) != (actual[i, arm] > 0))
    eq(score["mismatch"], wrong)
    np.testing.assert_allclose(score["maxError"], peak, rtol=0, atol=1e-12)
    eq(score["control"], peak[2] > 1e-4)
    valid = []
    for start in (0, 3):
        valid.append(
            peak[start : start + 2].max() <= 1e-4
            and wrong[start : start + 2].sum() == 0
        )
    eq(score["valid"], valid)
    for key in ("wall", "cpu"):
        y = raw[key]
        if y.shape != (24, 5) or y.dtype.kind != "i" or np.any(y <= 0):
            raise ValueError("Invalid clock")
        np.testing.assert_allclose(
            y.sum(0) / 24e6, score[key + "Ms"], rtol=0, atol=1e-10
        )
    y = np.sort(raw["wall"], axis=0)
    np.testing.assert_allclose(
        (y[21] * 3 + y[22] * 17) / 20e6, score["p95Ms"], rtol=0, atol=1e-10
    )
    ids = np.random.default_rng(923501).integers(24, size=(4096, 24))
    freq = np.stack([np.bincount(row, minlength=24) for row in ids])
    for k, first in enumerate((0, 3)):
        clocks = raw["wall"][:, first : first + 2]
        times = freq @ clocks
        ratios = np.sort((times[:, 1] - times[:, 0]) / times[:, 1])
        lo = (ratios[102] * 5 + ratios[103] * 3) / 8
        hi = (ratios[3992] * 3 + ratios[3993] * 5) / 8
        a, b = clocks.sum(0)
        gain = (b - a) / b
        np.testing.assert_allclose(
            [gain, lo, hi], [score["saving"][k], *score["ci"][k]], rtol=0, atol=1e-11
        )
        eq(score["faster"][k], valid[k] and 10 * (b - a) >= b and lo > 0)
    return {
        "reproduced": np.asarray(True),
        "valid": np.asarray(valid),
        "mismatch": wrong,
        "faster": score["faster"],
    }


def report():
    return {
        "run": 9236,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9227, 9230, 9234, 9235)],
        "layout": "Endpoint scores by tenant from R9227, sampled maps, timing order and bootstrap frequency reconstruction.",
    }, validate(
        m.gate.read(9227)["scores"],
        m.soft.read(9230)["posterior"],
        m.read(9234),
        m.read(9235),
    )


if __name__ == "__main__":
    m.io.save(m.file(9236, "verify"), *report())
