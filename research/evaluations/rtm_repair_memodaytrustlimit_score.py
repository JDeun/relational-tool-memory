"""R9384. Decision counts and finite oracle ceilings with shared routing."""

import numpy as np
import rtm_repair_memodaytrustlimit_data as m


def solve(correct):
    # Shape (model, two methods, chosen source, trust, context, item, true side).
    net = correct[:, 0].astype(np.int64) - correct[:, 1]
    address = net.sum(-2)
    return address, address.max(2), address.max((1, 2)), net.max((1, 2)).sum(-2)


def report():
    raw = m.pair.read(9368)["scores"][:, [0, 8]]
    labels = m.pair.focus.labels(m.pair.read(9365)["index"]).reshape(16, 16, 2)
    conflict = (labels[..., 0] != labels[..., 1]).astype(int)
    correct = (raw[..., None] > 0) == labels
    address, level, both, each = solve(correct)
    witness = m.read(9383)
    np.testing.assert_array_equal(
        correct[:, 0, ..., 0] != correct[:, 1, ..., 0], witness["flip"]
    )
    choice = m.log.read(9363)
    sel = (choice["sign"] < 0).astype(int)
    trust = choice["level"] - 4
    truth = (m.log.read(9361)["truth"][:, :, None] < 0).astype(int)
    ctx = np.arange(32) % 16
    upper = np.stack(
        [
            address[:, sel, trust, ctx, truth],
            level[:, sel, ctx, truth],
            np.broadcast_to(both[:, ctx, truth], (2, *sel.shape)),
            np.broadcast_to(each[:, ctx, truth], (2, *sel.shape)),
        ],
        -1,
    )
    bounds = upper.sum(-2)
    mean = bounds[:, :, :, :3].mean((1, 2, 3))
    codes = 2 * correct[:, 0].astype(int) + correct[:, 1]
    counts = np.empty((2, 5, 2, 2, 5, 4), np.int64)
    for model, phase in np.ndindex(2, 5):
        s = sel[:, :, phase]
        l = trust[:, :, phase]
        a = truth[:, :, 0]
        outcome = codes[model, s, l, ctx, :, a]
        group = conflict[ctx] * 10 + ((s == a) * 5 + l)[..., None]
        counts[model, phase] = np.bincount(
            (4 * group + outcome).ravel(), minlength=80
        ).reshape(2, 2, 5, 4)
    return {
        "run": 9384,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9361, 9363, 9365, 9368, 9383)],
        "layout": "Counts by model, phase, conflict, correct choice, level and outcome 2*internal+direct. Net gains at observed, best trust per address, best sign and trust per address and best sign and trust per item.",
    }, {"counts": counts, "bounds": bounds, "mean": mean, "limited": mean[:, 1:] < 8}


if __name__ == "__main__":
    m.io.save(m.file(9384, "score"), *report())
