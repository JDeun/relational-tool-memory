"""R9611. Event-by-event prior comparisons with the exact realized selectors."""

import numpy as np
import rtm_repair_memodaymixgain_fit as mix
import rtm_repair_memodaypriorcap_score as m
import rtm_repair_memodayselectgain_data as panel
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def compare(scores, hard, prior, truth, labels):
    if not np.isin([hard, prior], (0, 4, 8)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Invalid hard-tick data")
    net = np.zeros((2, 2, 16, 16, 2), np.int64)
    total = np.zeros((2, 2), np.int64)
    for site in range(32):
        ctx = site % 16
        truths = labels[ctx].T[(truth[..., site] < 0).astype(int)][:, None]
        a, b = hard[..., site] // 4, prior[..., site] // 4
        for model in range(2):
            diffs = []
            for s, path in enumerate((1, 12)):
                answers = scores[model, path, :, ctx] > 0
                diff = (answers[a] == truths).astype(int) - (answers[b] == truths)
                net[model, :, ctx, :, s] += diff.sum((0, 2))
                diffs.append(diff)
            total[model] += np.logical_or(diffs[0] > 0, diffs[1] > 0).sum((0, 2, 3))
    return net, total


def report():
    policy = panel.read(9593)
    hard, prior = policy["ticks"][[0, 2], ..., 1, :]
    truth = panel.read(9587)["truth"]
    labels = _labels(panel.read(9586)["index"], 958601).reshape(16, 16, 2)
    saved = m.read(9610)
    net, total = compare(policy["scores"], hard, prior, truth, labels)
    eq(saved["changed"], np.count_nonzero(hard != prior, axis=(0, 2, 3)))
    eq(saved["net"], net)
    eq(saved["oracle"], total / 1024)
    candidates = np.concatenate((np.zeros_like(net[..., :1]), net), axis=-1)
    ceiling = candidates.max(-1).sum((-1, -2))
    eq(saved["upper"], ceiling / 1024)
    eq(saved["excluded"], ceiling < 8192)
    realized = []
    for level, data in (
        (2 * policy["use"][:, 0], panel.read(9594)),
        (mix.read(9599)["level"], mix.read(9600)),
    ):
        picked = np.take_along_axis(candidates, level[:, None, :, :, None], axis=-1)
        gap = picked.sum((2, 3, 4))
        eq(data["gain"][:, :, 9], gap / 1024)
        if (gap > ceiling).any() or (ceiling > total).any():
            raise ValueError("Invalid realizable gain")
        realized.append(gap / 1024)
    return {
        "run": 9611,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9586, 9587, 9593, 9594, 9599, 9600, 9610)],
        "layout": "Enumeration of decisions for both sources. Recovered prior gaps for the two sealed gates by indexing the pooled payoff per item.",
    }, {"realized": np.stack(realized), "reproduced": np.asarray(True)}


if __name__ == "__main__":
    m.io.save(m.file(9611, "verify"), *report())
