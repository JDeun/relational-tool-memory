"""R9342. Rebuild latent outcomes and independently audit every downstream decision."""

import numpy as np
import rtm_repair_memodaylatentgroup_data as m
from rtm_repair_memodaylatentgroup_audit import check

eq = np.testing.assert_array_equal


def origins(bank, live):
    rng = np.random.default_rng(933901)
    for i in range(128):
        eq(live["runOrder"][i], rng.permutation(6))
        packed = 2 * np.unpackbits(bank["packed"][i], axis=-1).astype(int) - 1
        eq(bank["totals"][i], np.stack([packed.sum(0), packed[-8:].sum(0)]))
        altered = bank["truth"][i] != bank["oldTruth"][i]
        affected = bank["affected"][i]
        eq(altered[3], affected)
        eq(altered[4], False)
        if (altered[:, ~affected]).any():
            raise ValueError("Out-of-scope change")
        for j, mask in enumerate(
            (bank["hidden"][i], bank["rotated"][i], np.arange(32) < 16)
        ):
            eq(mask.reshape(2, 16).sum(1), [8, 8] if j < 2 else [16, 0])
            sub = altered[(0, 1, 5)[j], affected]
            difference = sub != mask[affected]
            eq(difference, difference[0])
    if np.any(live["wall"] <= 0) or np.any(live["cpu"] <= 0):
        raise ValueError("Invalid query timing")


def summary(bank, policy, score, payoff):
    nmatch = (bank["hidden"] == policy["group"]).sum(1)
    recovery = np.maximum(nmatch, 32 - nmatch) / 32
    eq(score["recovery"], recovery)
    true = bank["truth"][:, :, None, :]
    pred = policy["sign"]
    rel = 32 - np.count_nonzero(true != pred, axis=-1)
    eq(score["relation"], rel)
    count = np.zeros((128, 6, 6, 2, 7), dtype=np.int64)
    for a in range(32):
        table = payoff[:, :, a % 16].transpose(2, 3, 0, 1)
        count += table[(1 - pred[..., a]) // 2, (1 - true[..., a]) // 2]
    eq(score["hits"], count)
    draws = np.random.default_rng(934101).integers(128, size=(4096, 128))

    def compare(x, key, label):
        eq(x.mean(0), score[key])
        for j in np.ndindex(x.shape[1:]):
            y = x[(slice(None), *j)]
            bounds = np.percentile(y[draws].sum(-1), [2.5, 97.5]) / 128
            np.testing.assert_allclose(score[label][j], bounds, rtol=0, atol=1e-12)

    compare(np.stack([rel[:, :, 2] - rel[:, :, k] for k in (1, 4)], -1), "gain", "ci")
    compare(count[:, :, 2, :, 0] - count[:, :, 1, :, 0], "change", "bounds")
    compare(count[:, :, 2, :, :1] - count[:, :, 2, :, 1:], "margin", "interval")
    low = score["ci"][:, :, 0]
    limited = (
        recovery.mean() >= 0.90
        and score["gain"][0, 0] >= 2
        and low[0, 0] > 0
        and min(low[1:5, 0]) >= -1
    )
    eq(score["limited"], limited)
    eq(score["adopt"], limited and low[5, 0] >= -1)
    eq(score["compress"], score["gain"][0, 1] >= 1 and low[0, 1] > 0)
    for model in range(2):
        ci = score["bounds"][:, model, 0]
        eq(
            score["improve"][model],
            score["change"][0, model] >= 8 and ci[0] > 0 and ci[1:].min() >= -8,
        )
        eq(
            score["internal"][model],
            score["margin"][:, model].min() >= 8
            and score["interval"][:, model, :, 0].min() > 0,
        )


def report():
    bank, live, policy, score = [m.read(k) for k in range(9338, 9342)]
    origins(bank, live)
    check(bank, live, policy)
    summary(bank, policy, score, m.previous.read(9335)["payoff"])
    return {
        "run": 9342,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9335, 9338, 9339, 9340, 9341)],
        "layout": "Independent covariance, sign alignment, query selection, episode matching, changes and paired confidence bounds.",
    }, {
        "reproduced": np.asarray(True),
        **{
            k: score[k] for k in ("limited", "adopt", "compress", "improve", "internal")
        },
    }


if __name__ == "__main__":
    m.io.save(m.file(9342, "verify"), *report())
