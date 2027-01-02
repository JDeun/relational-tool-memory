"""R9444. Check both paths of the additive decomposition and each tick bound."""

import numpy as np
import rtm_repair_memodayblindrank_data as b
import rtm_repair_memodayjointsplit_policy as m
from rtm_repair_memodayfocuspair_panel import _labels
from rtm_repair_memodaylater_verify import _read
from rtm_repair_memodaymixfit_fit import heads

eq = np.testing.assert_array_equal


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def report():
    original = m.source.read(9439)["scores"]
    saved = m.source.read(9436)
    base = m.source.read(9440)
    scores = m.read(9442)["grid"]
    eq(scores[:, [0, 1, 3, 4]], original[:, [0, 5, 1, 7]])
    labels = _labels(m.source.read(9435)["index"], 943501).reshape(16, 16, 2)
    truth = b.read(9430)["truth"]
    tick = b.read(9432)["tick"]
    s = m.read(9443)
    close(s["context"][:, :, [0, 1, 3, 4]], base["context"][:, :, [0, 5, 1, 7]])
    rng = np.random.default_rng(944301)
    histories = rng.integers(128, size=(4096, 128))
    contexts = rng.integers(16, size=(4096, 16))
    weights = np.stack([np.bincount(row, minlength=128) for row in histories])
    for i in (0, 1):
        raw = m.source.read(9437 + i)
        left, right = raw["x"].astype(float)
        for j in range(9):
            x = (j * left + (8 - j) * right) / 8
            pair = np.concatenate([x, raw["combined"][0, j] - x], axis=-1)
            expected = _read(heads(saved, i), "blockPair", pair).reshape(16, 16)
            close(scores[i, 2, j], expected)
            eq(scores[i, 2, j] > 0, expected > 0)
        for j, arm in enumerate((3, 1)):
            upper = np.empty((16, 2), int)
            for t, side in np.ndindex(16, 2):
                correct = (scores[i, :, :, t] > 0) == labels[t, :, side]
                upper[t, side] = max(
                    a.sum() - d.sum()
                    for a, d in zip(correct[0], correct[arm], strict=True)
                )
            eq(s["best"][i, j], upper)
            total = sum(
                np.where(
                    truth[:, :, site] > 0, upper[site % 16, 0], upper[site % 16, 1]
                )
                for site in range(32)
            )
            eq(s["ceiling"][i, j], total)
        for j, k in enumerate((5, 3)):
            zi = np.zeros((128, 16))
            for site in range(32):
                target = np.where(
                    truth[:, :, site, None] > 0,
                    labels[site % 16, :, 0],
                    labels[site % 16, :, 1],
                )
                read = scores[i, 2, :, site % 16][tick[:, :, 3, :2, k, site]]
                zi[:, site % 16] += np.count_nonzero(
                    (read > 0) == target[:, :, None], axis=-1
                ).sum((1, 2))
            close(zi / 14, s["context"][i, j, 2])
            ii, iz, _, zz, h = s["context"][i, j]
            train = (ii - zi / 14 + iz - zz) / 2
            parts = np.stack([ii - h, zz - h, train, ii - zz - train, ii - zz])
            close(parts[0], parts[1] + parts[2] + parts[3])
            for a, d in enumerate(parts):
                close(s["gain"][i, j, a], d.sum() / 128)
                samples = (weights @ d)[np.arange(4096)[:, None], contexts].sum(
                    -1
                ) / 128
                close(s["ci"][i, j, a], np.percentile(samples, [2.5, 97.5]))
        for name, j in (("net", 4), ("direct", 1)):
            eq(s[name][i], s["gain"][i, 0, j] >= 8 and s["ci"][i, 0, j, 0] > 0)
    return {
        "run": 9444,
        "registration": m.REG,
        "sources": [
            m.PINS[n]
            for n in (9430, 9432, 9435, 9436, 9437, 9438, 9439, 9440, 9442, 9443)
        ],
        "layout": "Cross-fit grid, both decomposition paths, exact per-address ceilings and paired resampling.",
    }, {
        "reproduced": np.asarray(True),
        "net": s["net"],
        "direct": s["direct"],
        "reachable": s["ceiling"].mean((2, 3)) >= 8,
    }


if __name__ == "__main__":
    m.io.save(m.file(9444, "verify"), *report())
