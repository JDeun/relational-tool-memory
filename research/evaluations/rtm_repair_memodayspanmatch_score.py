"""R9221. Compare repeated pricing from the same post-attention boundary."""

import numpy as np
import rtm_repair_memodayspanmatch_measure as m


def grade(raw, policy, labels):
    ref = policy["scores"][:, [0, 1, 4, 5, 5, 6]]
    correct_choice = policy["direction"][0, :, :, None] > 0
    truth = np.where(correct_choice, labels[..., 0], labels[..., 1])
    scores = raw["scores"]
    pred = scores > 0
    gap = np.abs(scores - ref).max()
    diffs = np.count_nonzero(pred != (ref > 0))
    stable = bool(
        not diffs
        and gap <= 1e-4
        and not raw["drift"].any()
        and not raw["changes"].any()
        and np.array_equal(scores[0], scores[2])
    )
    hits = (pred == truth).sum((2, 3, 4))
    wall = raw["wall"] / 1e6
    full = wall.sum(2)
    totals = np.median(full, axis=0)
    saving = 1 - totals[4] / totals[3]
    draws = np.random.default_rng(922101).integers(24, size=(4096, 24))
    estimates = np.median(full[draws], axis=1)
    ci = np.quantile(1 - estimates[:, 4] / estimates[:, 3], [0.025, 0.975])
    faster = stable and saving >= 0.1 and ci[0] > 0
    dominates = (
        stable and hits[:, 3].sum() > hits[:, 0].sum() and totals[3] <= totals[0]
    )
    return {
        "hits": hits,
        "wallMs": np.median(wall, axis=0),
        "cpuMs": np.median(raw["cpu"], axis=0) / 1e6,
        "p95Ms": np.quantile(wall, 0.95, axis=0),
        "totalMs": totals,
        "rate": hits.sum(0) * 1000 / totals,
        "saving": np.asarray(saving),
        "ci": ci,
        "maxDiff": np.asarray(gap),
        "mismatch": np.asarray(diffs),
        "stable": np.asarray(stable),
        "faster": np.asarray(faster),
        "dominates": np.asarray(dominates),
    }


def report():
    return {
        "run": 9221,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9206, 9210, 9220)],
        "arms": m.ARMS,
        "seed": 922101,
        "layout": "Wall/CPU ms per phase, medians of combined phase times, correct per second for the last stage, paired folded vs full elapsed saving. Dominance requires both shorter or equal time and strictly more hits for concat vs internal.",
    }, grade(m.read(9220), m.span.read(9210), m.span.pairing()[1])


if __name__ == "__main__":
    m.io.save(m.file(9221, "score"), *report())
