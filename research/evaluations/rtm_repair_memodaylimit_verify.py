"""R8592. Prove queue extrema by sorted gains and check every two-read outcome."""

import numpy as np
import rtm_repair_memodaylimit_data as data


def bounds(a, b, margin):
    """An optimal set cannot leave a strictly larger gain unchosen."""
    g = b.astype(np.int64) - a.astype(np.int64)
    pos = np.argsort(np.abs(margin), axis=-1, kind="stable")
    gain = np.take_along_axis(g, pos, axis=-1)
    small = np.sort(g, axis=-1)
    start = a.sum(-1, dtype=np.int64)[..., None]
    total = g.sum(-1)[..., None]

    def cumsum(x):
        return np.concatenate([start, start + x.cumsum(-1)], -1)

    return np.stack(
        [
            cumsum(small),
            start + np.arange(9) / 8 * total,
            cumsum(gain),
            cumsum(small[..., ::-1]),
        ],
        -1,
    )


def report():
    score = data.read(8591)
    old = data.prior.read(8588)
    orders = data.prior.read(8585)
    labels = data.prior.read(8589)["target"]
    source = (labels == orders["test"][:, 1]).astype(int)
    np.testing.assert_array_equal(source, score["source"])
    np.testing.assert_array_equal(orders["test"].T[source[:, 0]], labels)
    hist = np.zeros((2, 3, 2, 2, 2, 2), dtype=np.int64)
    used = np.zeros_like(hist)
    for k, (start, end, actual, reader) in enumerate(((1, 16, 0, 0), (21, 17, 10, 2))):
        pred = old["prediction"]
        x, y = pred[:, :, start], pred[:, :, end]
        margin = old["single"][:, :, reader].reshape(2, 3, 32, 8)
        ranks = np.abs(margin).argsort(axis=-1, kind="stable").argsort(axis=-1)
        chosen = (ranks < 2).reshape(2, 3, 256, 1)
        np.testing.assert_array_equal(chosen[..., 0], old["mask"][:, :, actual])
        np.testing.assert_array_equal(np.where(chosen, y, x), pred[:, :, actual])
        a, b = (z == labels for z in (x, y))
        outcomes = bounds(
            a.sum(-1).reshape(margin.shape), b.sum(-1).reshape(margin.shape), margin
        )
        np.testing.assert_allclose(
            outcomes, score["scores"][:, :, k], rtol=0, atol=1e-12
        )
        for m in range(2):
            for j in range(3):
                code = 4 * source + 2 * a[m, j] + b[m, j]
                chosen_rows = chosen[m, j, :, 0]
                hist[m, j, k] = np.bincount(code.ravel(), minlength=8).reshape(2, 2, 2)
                used[m, j, k] = np.bincount(
                    code[chosen_rows].ravel(), minlength=8
                ).reshape(2, 2, 2)
    np.testing.assert_array_equal(hist, score["transitions"])
    np.testing.assert_array_equal(used, score["selected"])
    means = score["scores"].mean(axis=(1, 3)) / 256
    np.testing.assert_allclose(means, score["mean"], rtol=0, atol=1e-12)
    attainable = means[:, :, 2, 3]
    actual = means[:, :, 2, 2]
    full = means[:, :, 8, 2]
    return {
        "run": 8592,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8585, 8588, 8589, 8591)],
        "layout": "Two slots per eight prompts. Per backbone, then internal and linearF. The oracle is diagnostic only, and cannot change selection eligibility.",
    }, {
        "fullGap": attainable - full,
        "room": attainable - actual,
        "overUniform": actual - means[:, :, 2, 1],
        "withinTwoPoints": attainable >= full - 0.02,
        "roomFivePoints": attainable - actual >= 0.05,
        "unfixable": hist[..., 0, 0].sum((1, 3)),
        "rescued": used[..., 0, 1].sum((1, 3)),
        "lost": used[..., 1, 0].sum((1, 3)),
    }


if __name__ == "__main__":
    data.io.save(data.file(8592, "verify"), *report())
