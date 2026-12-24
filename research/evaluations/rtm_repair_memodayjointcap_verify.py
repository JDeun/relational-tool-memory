"""R9609. Enumerate reader hits and check integer certificates for both control sets."""

import numpy as np
import rtm_repair_memodaymixgain_fit as graded
import rtm_repair_memodayselectgain_data as panel
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def replay(raw, truth, ticks, labels):
    """Score all readers on every event before pooling either site or twin."""
    n = len(truth)
    eq(truth.shape, (n, 2, 32))
    eq(ticks.shape, (n, 2, 2, 32))
    eq(labels.shape, (16, 16, 2))
    if (
        not n
        or ticks.dtype.kind not in "iu"
        or not np.isin(ticks, (0, 4, 8)).all()
        or not np.isin(truth, (-1, 1)).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Invalid hard route, side or label")
    grids = []
    for key in ("pred", "boost"):
        x = raw[key]
        eq(x.shape, (8, 3, 16, 16))
        if not np.isfinite(x).all():
            raise ValueError("Invalid reader score")
        # Indexed by context, tick, item and reader (internal followed by controls).
        grids.append((x[[0, 3, 4, 5, 6, 7, 1]] > 0).transpose(2, 1, 3, 0))
    normal, high = grids
    hits = np.zeros((2, 16, 16, 3, 7), np.int64)
    for site in range(32):
        context = site % 16
        side = (truth[..., site] < 0).astype(int)
        target = labels[context].T[side][:, None, :, :, None]
        level = ticks[..., site] // 4
        # Each reader has its own neutral grid. Match all readers to the same target.
        hits[:, context, :, 0] += (normal[context, 1] == target).sum((0, 2))
        for strength, grid in enumerate((normal, high), 1):
            hits[:, context, :, strength] += (grid[context, level] == target).sum(
                (0, 2)
            )
    return hits[..., :1] - hits[..., 1:]


def differences(result):
    """Recover integer paired differences from the two relevance groups."""
    groups = result["groupSum"]
    eq(groups.shape, (2, 2, 26, 2))
    eq(groups.dtype, np.int64)
    total = groups.sum(-1)
    delta = total[..., :1] - total
    eq(result["gain"].shape, delta.shape)
    eq(result["gain"], delta / 1024)
    return delta[..., [3, 4, 5, 6, 7, 23]]


def verify(saved, net, contrast, mix):
    eq(net.shape, (2, 2, 16, 16, 3, 6))
    weights = saved["weights"]
    eq(weights.shape, (2, 2, 2, 6))
    eq(weights.dtype, np.int64)
    if (weights < 0).any() or (weights > 1024).any() or weights[..., 0, 5].any():
        raise ValueError("Invalid dual weights or control set")
    mass = weights.sum(-1)
    if (mass < 1).any() or (mass > 1024).any():
        raise ValueError("Invalid total dual weight")
    numerator = np.empty_like(mass)
    for model, regime, kind in np.ndindex(mass.shape):
        weighted = net[model, regime] @ weights[model, regime, kind]
        numerator[model, regime, kind] = np.maximum.reduce(weighted, axis=-1).sum()
    for name, expected in (
        ("net", net),
        ("numerator", numerator),
        ("upper", numerator / (1024 * mass)),
        ("excluded", numerator < 8192 * mass),
    ):
        eq(saved[name].shape, expected.shape)
        eq(saved[name].dtype, expected.dtype)
        eq(saved[name], expected)

    gains = np.stack([differences(contrast), differences(mix)])
    minimum = np.stack((gains[..., :5].min(-1), gains.min(-1)), -1)
    # For a common selector, min gain <= weighted average <= sum of itemwise maxima.
    weighted = np.einsum("smra,mrka->smrk", gains, weights)
    if (minimum * mass > weighted).any() or (weighted > numerator).any():
        raise ValueError("Realized gains violate the common-selector bound")
    return minimum / 1024


def report():
    import rtm_repair_memodayjointcap_score as m

    truth = panel.read(9587)["truth"]
    eq(len(truth), 512)
    ticks = panel.read(9593)["ticks"][0, ..., 1, :]
    labels = _labels(panel.read(9586)["index"], 958601).reshape(16, 16, 2)
    net = np.stack([replay(panel.read(n), truth, ticks, labels) for n in (9591, 9592)])
    realized = verify(m.read(9608), net, panel.read(9594), graded.read(9600))
    return {
        "run": 9609,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9586, 9587, 9591, 9592, 9593, 9594, 9600, 9608)
        ],
        "layout": "Event-level reader hits, integer dual bounds and realized minimum gains. Contrast/graded, model, regime, five direct controls/also untrained internal.",
    }, {"reproduced": np.asarray(True), "realized": realized}


if __name__ == "__main__":
    import rtm_repair_memodayjointcap_score as m

    m.io.save(m.file(9609, "verify"), *report())
