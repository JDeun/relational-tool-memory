"""R9200. Amortized throughput, correction cost and resident tensors."""

import numpy as np
import rtm_repair_memodayrevisioncost_measure as m


def grade(raw, policy):
    slots, pairs = raw["slots"], raw["pairs"]
    use_b = (policy["direction"][0, 0, slots] < 0).astype(int)
    truth = m.d.labels()[slots, pairs, use_b]
    branch = np.asarray([0, 0, 5, 3])
    phase = np.asarray([0, 0, 1, 2])
    expected = policy["pred"][
        phase, branch[:, None], 0, slots[:, None, None], pairs[:, None, None]
    ]
    scores = raw["scores"]
    correct = (scores > 0) == truth[:, None, None]
    hits = correct.sum(0)
    wall = raw["wall"].sum(-1) / 1e9
    cpu = raw["cpu"].sum((0, 3)) / 1e9
    total = wall.sum(0)
    rate = hits.sum(1) / total.sum(1)
    gap = rate[1] - rate[2:]
    kept = raw["bytes"].sum(-1)
    memory = kept[:, 1].sum() / kept[:, 0].sum()
    saving = 1 - total[1, 3] / total[0, 3]
    draw = np.random.default_rng(919902).integers(16, size=(4096, 16))
    timing = wall[draw].sum(1)
    boost = 1 - timing[:, 1, 3] / timing[:, 0, 3]
    rates = correct[draw].sum((1, 3)) / timing.sum(2)
    ci = np.quantile(
        np.column_stack((boost, rates[:, 1:2] - rates[:, 2:])), [0.025, 0.975], axis=0
    ).T
    mismatch = np.count_nonzero((scores > 0) != expected)
    diff = np.abs(scores[:, 0] - scores[:, 1]).max()
    stable = (
        mismatch == 0
        and np.array_equal(scores[..., 0], scores[..., 3])
        and diff <= 1e-4
    )
    improved = stable and saving >= 0.2 and ci[0, 0] > 0 and memory <= 1.15
    efficient = stable and (rate[1] >= 1.05 * rate[2:]).all() and (ci[1:, 0] > 0).all()
    return {
        "total": total,
        "cpu": cpu,
        "hits": hits,
        "bytes": kept.max(0),
        "memory": np.asarray(memory),
        "rate": rate,
        "gap": gap,
        "saving": np.asarray(saving),
        "ci": ci,
        "stable": np.asarray(stable),
        "improved": np.asarray(improved),
        "efficient": np.asarray(efficient),
        "mismatch": np.asarray(mismatch),
        "maxDiff": np.asarray(diff),
        "medianMs": np.median(wall, axis=0) * 1000,
        "p95Ms": np.quantile(wall, 0.95, axis=0) * 1000,
    }


def report():
    return {
        "run": 9200,
        "registration": m.REG,
        "sources": [m.d.PINS[k] for k in (9192, 9196, 9199)],
        "arms": m.ARMS,
        "seed": 919902,
        "layout": "16 paired policies. Seconds and hits per request, correct requests/s over all four, maximum resident tensor bytes, aggregate partial/full storage ratio, correction saving and two throughput gaps. CIs resample the complete four-request policy.",
    }, grade(m.read(9199), m.d.read(9196))


if __name__ == "__main__":
    m.io.save(m.file(9200, "score"), *report())
