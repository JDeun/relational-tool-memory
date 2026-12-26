"""R9585. Count oracle opportunities by context, true side and signed decision."""

import numpy as np
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def grouped(pred, boost, tick, truth, labels):
    n = len(truth)
    eq(pred.shape, (2, 8, 9, 16, 16))
    eq(boost.shape, (2, 8, 3, 16, 16))
    eq(tick.shape, (n, 2, 2, 32))
    eq(truth.shape, (n, 2, 32))
    eq(labels.shape, (16, 16, 2))
    if not (
        np.isfinite(pred).all()
        and np.isfinite(boost).all()
        and np.isin(tick, (0, 4, 8)).all()
        and np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Invalid reader or hard choice")
    weight = np.zeros((2, 3, 16, 2), dtype=np.int64)
    for cache, site in np.ndindex(2, 32):
        index = tick[:, cache, :, site].astype(int) // 4
        side = (truth[..., site] < 0).astype(int)
        weight[cache, :, site % 16] += np.bincount(
            (2 * index + side).ravel(), minlength=6
        ).reshape(3, 2)
    eq(weight.sum((1, 2, 3)), n * 64)
    # The common off path always ties. Each direction can qualify once per event.
    routes = np.stack((pred[:, :, ::4], boost))
    inside = (routes[:, :, 0, ..., None] > 0) == labels
    direct = (routes[:, :, 4, ..., None] > 0) == labels

    def total(mask):
        counts = mask.any(axis=0).sum(axis=-2)
        return np.einsum("mtcs,ktcs->mk", counts, weight)

    return total(inside & ~direct), total(direct & ~inside)


def report():
    import rtm_repair_memodaystrengthcap_score as m

    policy = m.b.read(9574)
    labels = _labels(m.b.read(9570)["index"], 957001).reshape(16, 16, 2)
    truth = m.b.read(9571)["truth"]
    eq(len(truth), 512)
    wins, losses = grouped(
        policy["pred"], policy["boost"], policy["ticks"][0, ..., 1, :], truth, labels
    )
    saved = m.read(9584)
    for name, value in (
        ("wins", wins),
        ("losses", losses),
        ("upper", wins / 1024),
        ("excluded", wins < 8192),
    ):
        eq(saved[name].shape, value.shape)
        eq(saved[name].dtype.kind, value.dtype.kind)
        eq(saved[name], value)
    return {
        "run": 9585,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9570, 9571, 9574, 9584)],
        "layout": "Independent grouped opportunities by backbone and cache type. Each possible winning direction counts once per event.",
    }, {"reproduced": np.asarray(True), "upper": wins / 1024}


if __name__ == "__main__":
    import rtm_repair_memodaystrengthcap_score as m

    m.io.save(m.file(9585, "verify"), *report())
