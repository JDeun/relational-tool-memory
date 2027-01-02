"""R9603. Enumerate all realized decisions and compare to the pooled bounds."""

import numpy as np
import rtm_repair_memodaymixgain_fit as m2
import rtm_repair_memodayselectgain_data as panel
import rtm_repair_memodaytickcap_score as m
from rtm_repair_memodayfocuspair_panel import _labels

eq = np.testing.assert_array_equal


def enumerate_gaps(scores, tick, truth, labels):
    n = len(truth)
    eq(tick.shape, (n, 2, 2, 32))
    if (
        not np.isin(tick, (0, 4, 8)).all()
        or not np.isin(truth, (-1, 1)).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite decisions and decisive routes")
    net = np.zeros((2, 2, 16, 16, 3, 2), np.int64)
    oracle = np.zeros((2, 2), np.int64)
    for j in range(32):
        k = j % 16
        side = (truth[..., j] < 0).astype(int)
        targets = labels[k].T[side][:, None]
        level = tick[..., j] // 4
        for i in range(2):
            gaps = []
            for inside, direct in ((1, 14), (12, 19)):
                yes = (scores[i, inside, :, k][level] > 0) == targets
                other = (scores[i, direct, :, k][level] > 0) == targets
                gaps.append(yes.astype(np.int8) - other)
            diff = np.stack(gaps, -1)
            oracle[i] += (diff > 0).any(-1).sum((0, 2, 3))
            for t in range(3):
                net[i, :, k, :, t] += np.where(
                    (level == t)[..., None, None], diff, 0
                ).sum((0, 2))
    return net, oracle


def report():
    policy = panel.read(9593)
    facts = _labels(panel.read(9586)["index"], 958601).reshape(16, 16, 2)
    net, oracle = enumerate_gaps(
        policy["scores"],
        policy["ticks"][0, ..., 1, :],
        panel.read(9587)["truth"],
        facts,
    )
    bound = m.read(9602)
    eq(bound["net"], net)

    def best(values):
        options = np.concatenate((np.zeros_like(values[..., :1]), values), -1)
        return (
            np.take_along_axis(options, options.argmax(-1)[..., None], axis=-1)
            .reshape(2, 2, -1)
            .sum(-1)
        )

    wins = best(net)
    blind = best(net.sum(-2))
    for key, value in (
        ("wins", wins),
        ("blindWins", blind),
        ("oracleWins", oracle),
        ("upper", wins / 1024),
        ("blind", blind / 1024),
        ("oracle", oracle / 1024),
        ("excluded", wins < 8192),
    ):
        eq(bound[key], value)
    # Both gates lack access to the chosen direction when setting strength.
    gaps = np.stack([panel.read(9594)["gain"][..., 4], m2.read(9600)["gain"][..., 4]])
    if (gaps > blind / 1024).any() or (blind > wins).any() or (wins > oracle).any():
        raise ValueError("Empirical gain exceeds a certified upper bound")
    return {
        "run": 9603,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9586, 9587, 9593, 9594, 9600, 9602)],
        "layout": "Enumerated outcome-level differences. Both realized blind gates must satisfy the tighter cap. Shortfall from blind ceiling per 512, contrast then graded, by model and regime.",
    }, {"reproduced": np.asarray(True), "shortfall": blind / 1024 - gaps}


if __name__ == "__main__":
    m.io.save(m.file(9603, "verify"), *report())
