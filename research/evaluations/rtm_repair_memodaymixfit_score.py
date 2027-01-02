"""R9393. Compare training and inference interventions using the same routing table."""

import numpy as np
import rtm_repair_memodaymixfit_data as m
from rtm_repair_memodayconfidencepair_score import diagnostics
from rtm_repair_memodaytrustlimit_score import solve


def measure(scores, labels, choice, truth):
    correct = (scores[..., None] > 0) == labels
    payoff = correct.sum(-2)
    selected = (choice["sign"] < 0).astype(int)
    levels = choice["level"] - 4
    actual = (truth[:, :, None] < 0).astype(int)
    ctx = np.arange(32) % 16
    conflict = (labels[..., 0] != labels[..., 1]).astype(int)
    hits = np.empty((2, 13, 128, 6, 5), np.int64)
    split = np.empty((2, 13, 2, 2, 2), np.int64)
    means = np.empty((2, 13, 128, 16))
    group = 4 * conflict[ctx] + 2 * (selected[:, :, :3] == actual)[..., None]
    for i in range(13):
        observations = payoff[:, i][:, selected, levels, ctx, actual]
        x = observations.reshape(2, 128, 6, 5, 2, 16).sum(4)
        hits[:, i] = x.sum(-1)
        means[:, i] = x[:, :, :, :3].mean((2, 3))
        for model in (0, 1):
            response = correct[
                model, i, selected[:, :, :3], levels[:, :, :3], ctx, :, actual
            ]
            split[model, i] = np.bincount(
                (group + response).ravel(), minlength=8
            ).reshape(2, 2, 2)
    _, trust, route, item = solve(correct[:, [0, 4]])

    def average(a):
        return a.sum(-1).mean((1, 2, 3))

    ceiling = np.column_stack(
        [
            average(trust[:, selected[:, :, :3], ctx, actual]),
            average(route[:, ctx, actual]),
            average(item[:, ctx, actual]),
        ]
    )
    contrasts = np.concatenate([means[:, :1] - means, means[:, 4:5] - means[:, 2:3]], 1)
    gain = contrasts.sum(-1).mean(-1)
    rng = np.random.default_rng(939301)

    def counts(n):
        return np.stack(
            [np.bincount(row, minlength=n) for row in rng.integers(n, size=(4096, n))]
        )

    sampled = np.einsum(
        "dh,maht,dt->dma", counts(128) / 128, contrasts, counts(16), optimize=True
    )
    ci = np.quantile(sampled, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    return {"hits": hits, "split": split, "ceiling": ceiling, "gain": gain, "ci": ci}


def report():
    conf = m.evidence()
    labels = m.pair.focus.labels(m.read(9386)["index"]).reshape(16, 16, 2)
    metrics = measure(m.read(9392)["scores"], labels, conf, m.log.read(9361)["truth"])
    restored = all(
        np.array_equal(conf[k][:, :, 1], conf[k][:, :, 4]) for k in ("sign", "level")
    )
    stable = np.array([restored and diagnostics(m.read(n)) for n in (9390, 9391)])
    good = (metrics["gain"] >= 8) & (metrics["ci"][..., 0] > 0)
    improve = stable & good[:, 6] & good[:, 12] & (metrics["gain"][:, 12] >= 24)
    metrics.update(
        stable=stable,
        improve=improve,
        inference=stable & good[:, 4],
        training=stable & good[:, 13],
        superior=improve & good[:, [1, 2, 3, 4, 7, 8, 9, 10]].all(1),
    )
    return {
        "run": 9393,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9361, 9363, 9386, 9390, 9391, 9392)],
        "seed": 939301,
        "layout": "Arm zero minus each arm, then four minus two. Primary three phases only. Counts by conflict, source accuracy and correctness. Oracle ceilings vs arm four.",
    }, metrics


if __name__ == "__main__":
    m.io.save(m.file(9393, "score"), *report())
