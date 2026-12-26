"""R9337. Audit paired worlds, information boundaries and answer-level changes."""

import numpy as np
import rtm_repair_memodayprobehistory_data as m
import rtm_repair_memodaytransferpair_data as transfer
from rtm_repair_memodayprobehistory_audit import check

eq = np.testing.assert_array_equal


def verify_seed(bank, base):
    eq(bank["route"], base["left"][:, ::4].reshape(32, 2))
    for i in range(128):
        rng = np.random.default_rng(9333000 + i)
        old = 2 * rng.integers(2, size=32) - 1
        eq(old, bank["oldTruth"][i])
        affected = np.zeros(32, bool)
        for start in (0, 16):
            affected[start + rng.choice(16, 8, replace=False)] = True
        eq(affected, bank["affected"][i])
        eq(rng.permutation(32), bank["tie"][i])
        rng.integers(2, size=(4096, 32), dtype=np.int8)
        positive = (old == 1) ^ (rng.random((4096, 32)) < 0.2)
        positive[-8:] ^= affected
        eq(np.packbits(positive, axis=-1), bank["packed"][i])
        eq(old != bank["truth"][i, 2], affected & (rng.random(32) < 0.5))
        eq(
            old != bank["truth"][i, 3],
            affected & (np.arange(32) // 16 == rng.integers(2)),
        )


def verify_payoff(base, raw, policy):
    answers = raw["pred"][:, 0][:, [0, 1, 6, 7, 8, 9, 10]]
    signs = raw["direction"][0]
    for c in range(16):
        sl = slice(4 * c, 4 * c + 4)
        pair = base["index"][sl]
        mask = np.array([2, 2, 1, 1])[:, None, None]
        target = (pair & mask) == 0
        for k in range(2):
            t = int(signs[0, 4 * c] != (1 - 2 * k))
            eq(signs[t, sl], 1 - 2 * k)
            correct = answers[:, :, t, sl, :, None] == target
            eq(policy["payoff"][:, :, c, k], correct.sum((2, 3)))
    eq(policy["payoff"][:, 1, :, 0], policy["payoff"][:, 1, :, 1])


def verify_scores(bank, live, policy, score):
    chosen = policy["sign"]
    truth = bank["truth"][:, None, :, None, :]
    ok = (chosen == truth).sum(-1)
    eq(ok, score["relation"])
    count = np.zeros((*ok.shape, 2, 7), dtype=np.int64)
    for a in range(32):
        table = policy["payoff"][:, :, a % 16].transpose(2, 3, 0, 1)
        count += table[(1 - chosen[..., a]) // 2, (1 - truth[..., a]) // 2]
    eq(count, score["hits"])
    if (live["wall"] <= 0).any() or (live["cpu"] <= 0).any():
        raise ValueError("Invalid SQL timing")
    rng = np.random.default_rng(933401)
    for order in live["runOrder"]:
        eq(order, rng.permutation(12))
    draws = np.random.default_rng(933601).integers(128, size=(4096, 128))

    def matched(x, point, bound):
        eq(x.mean(0), score[point])
        for idx in np.ndindex(x.shape[1:]):
            y = x[(slice(None), *idx)]
            interval = np.percentile(y[draws].mean(1), [2.5, 97.5])
            np.testing.assert_allclose(interval, score[bound][idx], rtol=0, atol=1e-12)

    matched(ok[:, :, :, 3] - ok[:, :, :, 2], "gain", "ci")
    matched(count[:, :, :, 3] - count[:, :, :, 2], "change", "bounds")
    main = count[:, -1, :, 3]
    matched(main[..., :1] - main[..., 1:], "margin", "interval")
    for name, data in (
        ("meanUs", live["wall"].mean(0)),
        ("p95Us", np.percentile(live["wall"], 95, axis=0)),
        ("cpuUs", live["cpu"].mean(0)),
    ):
        np.testing.assert_allclose(score[name], data / 1000, rtol=0, atol=1e-12)
    eq(
        score["adopt"],
        score["gain"][2, 3] >= 2
        and score["ci"][2, 3, 0] > 0
        and min(score["ci"][2, :3, 0]) >= -1,
    )
    for i in range(2):
        low = score["bounds"][2, :, i, 0, 0]
        eq(
            score["improve"][i],
            score["change"][2, 3, i, 0] >= 8 and low[3] > 0 and min(low[:3]) >= -8,
        )
        eq(
            score["internal"][i],
            score["margin"][:, i].min() >= 8
            and score["interval"][:, i, :, 0].min() > 0,
        )


def report():
    bank, live, policy, score = [m.read(n) for n in range(9333, 9337)]
    base = transfer.read(9323)
    verify_seed(bank, base)
    check(bank, live, policy)
    verify_payoff(base, transfer.read(9326), policy)
    verify_scores(bank, live, policy, score)
    return {
        "run": 9337,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9323, 9326, 9333, 9334, 9335, 9336)],
        "layout": "Regenerated observations, endpoints, ranking, probes, source direction, all payoff entries, counts, paired intervals and adoption tests.",
    }, {
        "reproduced": np.asarray(True),
        **{k: score[k] for k in ("adopt", "improve", "internal")},
    }


if __name__ == "__main__":
    m.io.save(m.file(9337, "verify"), *report())
