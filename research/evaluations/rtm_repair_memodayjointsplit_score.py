"""R9443. Split gains across training and inference and bound trust selection."""

import numpy as np
import rtm_repair_memodayblindrank_data as b
import rtm_repair_memodayjointsplit_policy as m


def decompose(context):
    ii, iz, zi, zz, h = np.moveaxis(context, 2, 0)
    return np.stack(
        [
            ii - h,
            zz - h,
            ((ii - zi) + (iz - zz)) / 2,
            ((ii - iz) + (zi - zz)) / 2,
            ii - zz,
        ],
        axis=2,
    )


def report():
    truth = b.read(9430)["truth"]
    side = (truth < 0).astype(int)
    tick = b.read(9432)["tick"]
    panel = m.source.read(9435)
    labels = m.source.pair.focus.labels(panel["index"]).reshape(16, 16, 2)
    grid = m.read(9442)["grid"]
    value = ((grid[..., None] > 0) == labels).sum(-2)
    ctx = np.arange(32) % 16
    expected = np.empty((2, 2, 5, 128, 16))
    for i, j, k in np.ndindex(2, 2, 5):
        p = tick[:, :, 3, :2, (5, 3)[j]]
        credit = value[i, k][p, ctx, side[:, :, None]]
        expected[i, j, k] = credit.reshape(128, 7, 2, 2, 16).sum(3).mean((1, 2))
    split = decompose(expected)
    rng = np.random.default_rng(944301)

    def counts(n):
        return np.stack(
            [np.bincount(row, minlength=n) for row in rng.integers(n, size=(4096, n))]
        )

    draws = np.einsum(
        "dh,mpaht,dt->dmpa", counts(128) / 128, split, counts(16), optimize=True
    )
    gain = split.sum(-1).mean(-1)
    ci = np.moveaxis(np.quantile(draws, [0.025, 0.975], axis=0), 0, -1)
    best = (value[:, :1] - value[:, [3, 1]]).max(2)
    ceiling = np.stack(
        [row[ctx, side].sum(-1) for row in best.reshape(4, 16, 2)]
    ).reshape(2, 2, 128, 7)
    accepted = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0)
    return {
        "run": 9443,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9430, 9432, 9435, 9442)],
        "seed": 944301,
        "layout": "Full change, direct change, mean training effect, mean read effect, net internal. Upper advantage per model and comparator (block/block, internal/block), history and environment. One shared trust tick for all 16 items at each address.",
    }, {
        "context": expected,
        "gain": gain,
        "ci": ci,
        "best": best,
        "ceiling": ceiling,
        "net": accepted[:, 4],
        "direct": accepted[:, 1],
    }


if __name__ == "__main__":
    m.io.save(m.file(9443, "score"), *report())
