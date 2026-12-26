"""R9428. End-to-end amendment and full-state readout costs at matched reuse."""

import numpy as np
import rtm_repair_memodaypolyhistory_qwen as m
from rtm_repair_memodaypolyhistory_audit import expectations


def ratios(wall, hits):
    cost = wall.mean(0)
    rate = hits.sum(-1) / cost
    return np.concatenate(
        [(1 - cost[..., 1:2] / cost[..., 0:1]), rate[..., 1:2] / rate[..., 2:5]],
        axis=-1,
    )


def evaluate(raw, truth, draws):
    scores = raw["scores"]
    hits = ((scores > 0) == truth.reshape(32, 16)).sum((-1, -2))
    ns = raw["ns"]
    elapsed = ns[..., 0] / 1e6
    wall = elapsed.sum(-1)
    total = wall.mean(0)
    cpu = ns[..., 1].sum(-1).mean(0) / 1e6
    peak = ns[..., 2].max((0, -1))
    timing = np.stack(
        [
            total,
            np.quantile(wall, 0.95, axis=0),
            cpu,
            elapsed[..., :1].sum(-1).mean(0),
            elapsed[..., 1:].sum(-1).mean(0),
        ],
        axis=-1,
    )
    point = ratios(wall, hits)
    sampled = ratios(wall[draws].swapaxes(0, 1), hits)
    ci = np.quantile(sampled, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    difference = abs(scores[:, 0] - scores[:, 1]).max()
    flip = np.count_nonzero((scores[:, 0] > 0) != (scores[:, 1] > 0))
    restore = np.all(raw["restoration"] == 0) and np.all(
        scores[:, :, ::2] == scores[:, :, :1]
    )
    valid = restore and flip == 0 and difference <= 1e-4 and raw["errors"].max() <= 1e-3
    reuse = valid and ci[-1, 0, 0] >= 0.2
    compare = point[-1, 1:]
    quality = hits[-1].mean(1)
    win = (
        valid
        and min(compare) >= 1.1
        and ci[-1, 1:, 0].min() > 1
        and quality[1] >= quality[2:5].max() - 1
    )
    return {
        "hits": hits,
        "timing": timing,
        "peak": peak,
        "bytes": raw["storage"][0],
        "rate": hits.sum(-1) * 1000 / total,
        "point": point,
        "ci": ci,
        "error": np.array([difference, raw["errors"].max(), flip]),
        "restored": np.asarray(restore),
        "valid": np.asarray(valid),
        "reuse": np.asarray(reuse),
        "win": np.asarray(win),
    }


def report():
    draws = np.random.default_rng(942801).integers(24, size=(4096, 24))
    _, truth = expectations()
    rows = [evaluate(m.read(n), truth, draws) for n in (9426, 9427)]
    return {
        "run": 9428,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9386, 9426, 9427)],
        "seed": 942801,
        "layout": "Backbone, history length, method, phase. Timing in ms: nine-stage mean, p95, CPU mean, initial mean, sum of eight updates. Point and CI for internal wall reduction, throughput ratios vs avgX, avgZ and insideOnZ. Wall variation bootstrapped over rounds, not accuracy.",
    }, {k: np.stack([row[k] for row in rows]) for k in rows[0]}


if __name__ == "__main__":
    m.io.save(m.file(9428, "score"), *report())
