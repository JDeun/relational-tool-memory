"""R9347. Independently count corrected addresses and score the two hypotheses."""

import numpy as np
import rtm_repair_memodaycompete_data as m
from rtm_repair_memodaycompete_audit import check

eq = np.testing.assert_array_equal


def verify(bank, live, p, s, payoff):
    check(bank, live, p)
    eq(live["damage"], np.random.default_rng(934402).integers(8, size=128))
    rng = np.random.default_rng(934401)
    for i in range(128):
        eq(live["runOrder"][i], rng.permutation(6))
        signed = 2 * np.unpackbits(bank["packed"][i], axis=1).astype(int) - 1
        eq(bank["totals"][i], np.stack((signed.sum(0), signed[-8:].sum(0))))
    truth = bank["truth"][:, None, :, None, :]
    pred = p["sign"]
    eq(pred[:, 0], pred[:, 2])
    eq(p["prefer"][:, 0], p["prefer"][:, 2])
    eq(s["restored"], True)
    rel = 32 - np.count_nonzero(pred != truth, axis=-1)
    eq(rel, s["relation"])
    count = np.zeros((*rel.shape, 2, 7), np.int64)
    for a in range(32):
        table = payoff[:, :, a % 16].transpose(2, 3, 0, 1)
        count += table[(1 - pred[..., a]) // 2, (1 - truth[..., a]) // 2]
    eq(count, s["hits"])
    draws = np.random.default_rng(934601).integers(128, size=(4096, 128))

    def summary(x, key, label):
        eq(x.mean(0), s[key])
        for j in np.ndindex(x.shape[1:]):
            y = x[(slice(None), *j)]
            bounds = np.percentile(y[draws].mean(1), [2.5, 97.5])
            np.testing.assert_allclose(bounds, s[label][j], rtol=0, atol=1e-12)

    summary(np.stack([rel[..., 6] - rel[..., j] for j in (1, 2, 4)], 3), "gain", "ci")
    summary(
        np.stack(
            [count[:, :, :, 6, :, 0] - count[:, :, :, j, :, 0] for j in (1, 2, 4)], 3
        ),
        "change",
        "bounds",
    )
    summary(count[:, 0, :, 6, :, :1] - count[:, 0, :, 6, :, 1:], "margin", "interval")

    def passed(gain, lower, scale):
        return (
            min(gain[0, 0], gain[5, 1]) >= scale
            and min(lower[0, 0], lower[5, 1]) > 0
            and lower[:, :2].min() >= (-1 if scale == 2 else -8)
        )

    for phase in (0, 1, 2):
        ok = passed(s["gain"][phase], s["ci"][phase, ..., 0], 2)
        eq(s["adopt"][phase], ok)
        for i in range(2):
            eq(
                s["improve"][phase, i],
                ok
                and passed(
                    s["change"][phase, ..., i], s["bounds"][phase, ..., i, 0], 8
                ),
            )
    for i in range(2):
        eq(
            s["internal"][i],
            s["margin"][:, i].min() >= 8 and s["interval"][:, i, :, 0].min() > 0,
        )


def report():
    s = m.read(9346)
    verify(
        m.read(9343),
        m.read(9344),
        m.read(9345),
        s,
        m.latent.previous.read(9335)["payoff"],
    )
    return {
        "run": 9347,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9335, 9343, 9344, 9345, 9346)],
        "layout": "Recomputed ranking, probes, preferences, per-institution choices, counts, confidence intervals and thresholds.",
    }, {
        "reproduced": np.asarray(True),
        **{k: s[k] for k in ("adopt", "improve", "restored", "internal")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9347, "verify"), *report())
