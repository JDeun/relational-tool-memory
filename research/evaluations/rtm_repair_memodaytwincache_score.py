"""R9455. Count only corrupted phases for quality and latency."""

import numpy as np
import rtm_repair_memodaytwincache_data as m
from rtm_repair_memodaytwincache_exact import value


def expected():
    result = [
        [value(k, shared=shared, assume_shared=assume) for k in m.POLICIES]
        for shared, assume in ((False, False), (True, True), (True, False))
    ]
    return np.asarray(result, float), np.array(
        [[str(v) for v in row] for row in result]
    )


def evaluate(bank, raw):
    stale = raw["prob"][:, :, :, 1]
    flip = (bank["truth"] != bank["old"][:, None])[:, None, :, None, :]
    hit = ((stale > 0.5) == flip).sum(-1)
    brier = ((stale - flip) ** 2).mean(-1)
    counts = hit.mean(2)
    paired = counts - counts[..., :1]
    draw = np.random.default_rng(945501).integers(len(hit), size=(4096, len(hit)))
    w = np.stack([np.bincount(r, minlength=len(hit)) for r in draw]) / len(hit)
    ci = np.moveaxis(
        np.quantile(np.einsum("rh,hsp->rsp", w, paired), [0.025, 0.975], axis=0), 0, -1
    )
    theory, fractions = expected()
    diff = theory[[0, 2]] - theory[[0, 2], :1]
    restored = all(
        np.array_equal(raw[k][:, :, :, :2], raw[k][:, :, :, 2:])
        for k in ("site", "copy", "prob", "reply")
    )
    passed = (
        (diff[:, -1] >= 0.5)
        & (paired.mean(0)[:, -1] >= 0.5)
        & (ci[:, -1, 0] > 0)
        & restored
    )
    ns = raw["ns"][:, :, :, 1] / 1e3
    axes = (0, 2)
    cost = np.stack(
        [
            ns[..., 0].mean(axes),
            np.median(ns[..., 0], axis=axes),
            np.percentile(ns[..., 0], 95, axis=axes),
            ns[..., 1].mean(axes),
        ],
        -1,
    )
    return {
        "hits": hit,
        "brier": brier,
        "gain": paired.mean(0),
        "ci": ci,
        "theory": theory,
        "fractions": fractions,
        "rechecks": raw["copy"][:, :, :, 1].sum(-1).mean(axes),
        "cost": cost,
        "restored": np.asarray(restored),
        "passed": passed,
        "universal": np.asarray(passed.all()),
    }


def report():
    return {
        "run": 9455,
        "registration": m.REG,
        "sources": [m.PINS[9453], m.PINS[9454]],
        "policies": m.POLICIES,
        "seed": 945501,
        "layout": "Stale phase only. Gains against fresh per 32, pairing both twins within history. Theory independent, shared correct, shared mismatched. Wall mean, median, p95, CPU mean in us.",
    }, evaluate(m.read(9453), m.read(9454))


if __name__ == "__main__":
    m.io.save(m.file(9455, "score"), *report())
