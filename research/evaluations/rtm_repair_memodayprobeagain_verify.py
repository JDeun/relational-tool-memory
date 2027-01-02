"""R9355. Verify interventions, exact reply replacements and paired costs."""

import numpy as np
import rtm_repair_memodayprobeagain_data as m
from rtm_repair_memodayprobeagain_audit import check

eq = np.testing.assert_array_equal


def verify(bank, raw, s, payoff):
    check(bank, raw)
    rng = np.random.default_rng(935301)
    for row in raw["runOrder"]:
        eq(row, rng.permutation(54))
    pred = raw["sign"]
    truth = bank["truth"][:, :, None, None, :]
    relation = 32 - np.count_nonzero(pred != truth, axis=-1)
    eq(s["relation"], relation)
    hits = np.zeros((*relation.shape, 2, 7), dtype=np.int64)
    for a in range(32):
        table = payoff[:, :, a % 16].transpose(2, 3, 0, 1)
        hits += table[(1 - pred[..., a]) // 2, (1 - truth[..., a]) // 2]
    eq(hits, s["hits"])
    draws = np.random.default_rng(935401).integers(128, size=(4096, 128))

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
    repeated = np.zeros((6, 3, 3), np.int64)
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
        data = raw[clock].reshape(-1, 3)
        if (data <= 0).any():
            raise ValueError("Missing timestamp")
        eq(data.mean(0) / 1000, s["meanUs" if clock == "wall" else "cpuUs"])
    np.testing.assert_allclose(
        np.percentile(raw["wall"].reshape(-1, 3), 95, axis=0) / 1000,
        s["p95Us"],
        atol=1e-12,
        rtol=0,
    )


def report():
    score = m.read(9354)
    verify(m.read(9352), m.read(9353), score, m.latent.previous.read(9335)["payoff"])
    return {
        "run": 9355,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9335, 9352, 9353, 9354)],
        "layout": "Independently reconstructed the eight-site boundary, omissions and their order, faulty and corrected replies, answer counts, timing and adoption.",
    }, {
        "reproduced": np.asarray(True),
        "adopt": score["adopt"],
        "improve": score["improve"],
    }


if __name__ == "__main__":
    m.io.save(m.file(9355, "verify"), *report())
