"""R9359. Verify interventions, exact reply replacements and paired costs."""

import numpy as np
import rtm_repair_memodayuniquereply_data as m
from rtm_repair_memodayuniquereply_audit import check

eq = np.testing.assert_array_equal


def verify(bank, raw, s, payoff):
    check(bank, raw)
    rng = np.random.default_rng(935701)
    for row in raw["runOrder"]:
        eq(row, rng.permutation(72))
    pred = raw["sign"]
    truth = bank["truth"][:, :, None, None, :]
    relation = 32 - np.count_nonzero(pred != truth, axis=-1)
    eq(s["relation"], relation)
    hits = np.zeros((*relation.shape, 2, 7), dtype=np.int64)
    for a in range(32):
        table = payoff[:, :, a % 16].transpose(2, 3, 0, 1)
        hits += table[(1 - pred[..., a]) // 2, (1 - truth[..., a]) // 2]
    eq(hits, s["hits"])
    draws = np.random.default_rng(935801).integers(128, size=(4096, 128))

    def compare(x, key, label):
        eq(x.mean(0), s[key])
        for j in np.ndindex(x.shape[1:]):
            y = x[(slice(None), *j)]
            q = np.percentile(y[draws].mean(1), [2.5, 97.5])
            np.testing.assert_allclose(q, s[label][j], rtol=0, atol=1e-12)

    def assess(x, key, ci, change, bounds, threshold, limit, out):
        diff = np.stack([x[:, :, :, 2] - x[:, :, :, j] for j in range(2)], axis=3)
        compare(diff, change, bounds)
        primary = (diff[:, 0, 1] + diff[:, 5, 1]) / 2
        compare(primary, key, ci)
        low = np.stack(
            [
                s[bounds][w, c, :, ..., 0]
                for w in range(6)
                for c in range(3)
                if (w, c) not in ((0, 1), (5, 1))
            ]
        )
        eq(
            s[out],
            (s[key].min(0) >= threshold)
            & (s[ci][..., 0].min(0) > 0)
            & (low.min((0, 1)) >= -limit),
        )

    assess(relation, "gain", "ci", "change", "bounds", 0.25, 0.5, "adopt")
    assess(
        hits[..., 0], "result", "interval", "answer", "answerBounds", 1, 3, "improve"
    )
    diff = relation[..., 2] - relation[..., 3]
    compare(
        np.stack(
            [(diff[:, 0, 1] + diff[:, 5, 1]) / 2, (diff[:, 1, 0] + diff[:, 2, 0]) / 2],
            1,
        ),
        "old",
        "oldCI",
    )
    eq(
        s["replace"],
        bool(
            s["adopt"]
            and s["oldCI"][0, 0] >= -0.25
            and s["old"][1] >= 0.15
            and s["oldCI"][1, 0] > 0
        ),
    )
    repeated = np.zeros((6, 3, 4), np.int64)
    found = np.zeros_like(repeated)
    for i, last in enumerate(raw["last"]):
        again = np.isin(last, raw["order"][i, :7])
        repeated += again
        found[:, 1:] += again[:, 1:] & (
            last[:, 1:] == raw["order"][i, raw["damage"][i]]
        )
    eq(repeated, s["repeated"])
    eq(found, s["found"])
    for clock in ("wall", "cpu"):
        data = raw[clock].reshape(-1, 4)
        if (data <= 0).any():
            raise ValueError("Missing timestamp")
        eq(data.mean(0) / 1000, s["meanUs" if clock == "wall" else "cpuUs"])
    np.testing.assert_allclose(
        np.percentile(raw["wall"].reshape(-1, 4), 95, axis=0) / 1000,
        s["p95Us"],
        atol=1e-12,
        rtol=0,
    )


def report():
    score = m.read(9358)
    verify(m.read(9356), m.read(9357), score, m.latent.previous.read(9335)["payoff"])
    return {
        "run": 9359,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9335, 9356, 9357, 9358)],
        "layout": "Independently reconstructed the eight-site boundary, omissions and their order, faulty and corrected replies, answer counts, timing and adoption.",
    }, {
        "reproduced": np.asarray(True),
        "replace": score["replace"],
        "adopt": score["adopt"],
        "improve": score["improve"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9359, "verify"), *report())
