"""R9364. Rebuild the trust calibration and independent probability assessment."""

import numpy as np
import rtm_repair_memodayconfidencelog_fit as m
from rtm_repair_memodayconfidencelog_audit import check

eq = np.testing.assert_array_equal


def verify(fit, bank, live, s):
    train = m.previous.read(9356)
    predicted, cells = check(train, m.previous.read(9357), seed=935701)
    cells = cells[:, :, :3]
    good = predicted[:, :, :3] == train["truth"][:, :, None]
    n = np.array([(cells == i).sum() for i in range(96)])
    correct = np.array([((cells == i) & good).sum() for i in range(96)])
    eq(fit["n"], n)
    eq(fit["success"], correct)
    prob = np.array(
        [max(0.5, (k + 1) / (v + 2)) for k, v in zip(correct, n, strict=True)]
    )
    eq(fit["trust"], prob)
    eq(fit["constant"], correct.sum() / n.sum())
    level = np.array([round(float(x) * 8) for x in prob], dtype=np.int8)
    eq(fit["level"], level)
    sign, cell = check(bank, live)
    eq(s["sign"], sign)
    eq(s["cell"], cell)
    eq(s["level"], level[cell])
    right = sign == bank["truth"][:, :, None]
    loss = np.stack(
        [
            np.square(x - right.astype(float)).mean(-1)
            for x in (1.0, fit["constant"], level[cell] / 8, prob[cell])
        ],
        -1,
    )
    np.testing.assert_allclose(s["brier"], loss, atol=1e-14, rtol=0)
    for i in range(5):
        mask = level[cell[:, :, :3]] == 4 + i
        eq(s["count"][i], mask.sum())
        eq(s["success"][i], right[:, :, :3][mask].sum())
    delta = loss[:, :, :3, :] - loss[:, :, :3, 2, None]
    means = delta.mean((1, 2))[:, [0, 1, 3]]
    rng = np.random.default_rng(936301)
    draws = rng.integers(128, size=(4096, 128))
    low, high = np.percentile(means[draws].mean(1), [2.5, 97.5], axis=0)
    np.testing.assert_allclose(s["ci"], np.stack([low, high], 1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(s["gain"], means.mean(0), atol=1e-12, rtol=0)
    eq(s["restored"], True)
    eq(
        s["adopt"],
        min(means.mean(0)[:2]) >= 0.005
        and min(low[:2]) > 0
        and delta[..., 1].mean((0, 2)).min() >= -0.01,
    )


def report():
    s = m.read(9363)
    verify(m.read(9360), m.read(9361), m.read(9362), s)
    return {
        "run": 9364,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9356, 9357, 9360, 9361, 9362, 9363)],
        "layout": "Reconstructed calibration channels, holdout observation cells, corrected and reversed responses, squared losses and paired limits.",
    }, {"reproduced": np.asarray(True), "adopt": s["adopt"]}


if __name__ == "__main__":
    m.io.save(m.file(9364, "verify"), *report())
