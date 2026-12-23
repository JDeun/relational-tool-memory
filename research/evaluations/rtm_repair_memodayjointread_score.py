"""R9440. Cross histories and held-out bilingual contexts without resampling edits."""

import numpy as np
import rtm_repair_memodayblindrank_data as b
import rtm_repair_memodayjointread_data as m


def evaluate(scores, labels, tick, direction):
    # Counts by truth side for each frozen reader at all nine weights.
    correct = ((scores[..., None] > 0) == labels).sum(-2)
    ctx = np.arange(32) % 16
    actual = (direction < 0).astype(int)[:, :, None, :]
    hits = np.empty((2, 2, 11, 128, 7, 4), np.int16)
    context = np.empty((2, 2, 11, 128, 16))
    for i, j, k in np.ndindex(2, 2, 11):
        choices = tick[:, :, 3, :, (5, 3)[j]]
        credit = correct[i, k][choices, ctx, actual].reshape(128, 7, 4, 2, 16).sum(-2)
        hits[i, j, k] = credit.sum(-1)
        context[i, j, k] = credit[:, :, :2].mean((1, 2))
    restored = np.array_equal(tick[:, :, :, :2], tick[:, :, :, 2:]) and np.array_equal(
        hits[..., :2], hits[..., 2:]
    )
    diff = context[:, :, :1] - context
    rng = np.random.default_rng(944001)

    def counts(n):
        return np.stack(
            [np.bincount(row, minlength=n) for row in rng.integers(n, size=(4096, n))]
        )

    draw = np.einsum(
        "dh,mpaht,dt->dmpa", counts(128) / 128, diff, counts(16), optimize=True
    )
    gain = diff.sum(-1).mean(-1)
    ci = np.moveaxis(np.quantile(draw, [0.025, 0.975], axis=0), 0, -1)
    pass_arm = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0)
    improve = pass_arm[:, 7] & restored
    direct = [1, 2, 3, 4, 5, 8, 9]
    superior = (
        improve
        & pass_arm[:, [*direct, 6, 10]].all(-1)
        & (gain[:, 1, direct] >= -1).all(-1)
    )
    return {
        "hits": hits,
        "context": context,
        "gain": gain,
        "ci": ci,
        "restored": np.asarray(restored),
        "improve": improve,
        "superior": superior,
    }


def report():
    labels = m.pair.focus.labels(m.read(9435)["index"]).reshape(16, 16, 2)
    return {
        "run": 9440,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9430, 9432, 9435, 9439)],
        "seed": 944001,
        "layout": "Hits by model, interval mixture or majority, arm, history, environment, phase. Context totals retain all paired items and institutions. Joint minus each, history and context paired bootstrap. Restoration is exact at all selected weight indices and counts. Superiority conditional on R9441 hook checks.",
    }, evaluate(
        m.read(9439)["scores"], labels, b.read(9432)["tick"], b.read(9430)["truth"]
    )


if __name__ == "__main__":
    m.io.save(m.file(9440, "score"), *report())
