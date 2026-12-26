"""R9308. Include the initial materialization and every subsequent correction."""

import numpy as np
import rtm_repair_memodayreusefull_measure as m
from rtm_repair_memodayreflect_linear import predict


def rules(stable, elapsed, correct, ci):
    return {
        "reduced": np.asarray(
            stable and 5 * elapsed[4] <= 4 * elapsed[0] and ci[0, 0] > 0
        ),
        "superior": np.asarray(
            stable and (correct[4] >= correct[6:]).all() and (ci[1:, 0] > 1).all()
        ),
    }


def benchmark(policy, heads, raw):
    idx = np.asarray(m.TOPOLOGY)
    phase = np.asarray(m.EVIDENCE)
    signs = policy["direction"]
    labels = np.stack([m.focus.labels(k) for k in raw["index"]])
    target = np.where(
        signs[0, ..., None] > 0, labels[idx, None, ..., 0], labels[idx, None, ..., 1]
    )
    changed = np.stack(
        [
            np.stack([predict(x, heads, k) for x in h])
            for h, k in zip(
                raw["newState"], ("shared", "shared", "direct", "post"), strict=True
            )
        ]
    )
    baseline = policy["scores"][phase][:, [0, 1, 6, 7]]
    swapped = signs[phase] != signs[0]
    baseline[idx == 1] = np.where(
        swapped[idx == 1, None, :, :, None], changed[:, ::-1], changed
    )
    expected = np.tile(baseline.transpose(1, 0, 2, 3, 4), (2, 1, 1, 1, 1))
    y = raw["scores"]
    pred = raw["pred"]
    limits = (raw["retained"] <= 512 * 1025 * 4).all() and (
        raw["metadata"] <= 4096
    ).all()
    stable = bool(
        limits
        and np.array_equal(raw["direction"], signs[phase])
        and (raw["stateError"] <= 1e-4).all()
        and np.isfinite(y).all()
        and np.max(np.abs(y - expected)) <= 1e-4
        and (pred == (expected > 0)).all()
        and (pred == (y > 0)).all()
        and np.max(np.abs(y[:, :4] - y[:, 4:])) <= 1e-4
        and np.array_equal(y[:, :, [0, 0, 0, 4]], y[:, :, [1, 3, 7, 6]])
    )
    hits = (pred[0] == target).sum((2, 3, 4))
    return hits, stable


def grade(policy, heads, raw):
    hits, stable = benchmark(policy, heads, raw)
    correct = hits.sum(1)
    times = raw["wall"]
    cycle = times.sum(2)

    def ratios(cost):
        rate = correct / cost
        return np.stack(
            [
                1 - cost[..., 4] / cost[..., 0],
                rate[..., 4] / rate[..., 6],
                rate[..., 4] / rate[..., 7],
            ],
            axis=-1,
        )

    draw = np.random.default_rng(930801).integers(24, size=(4096, 24))
    effect = ratios(cycle.mean(0))
    ci = np.quantile(ratios(cycle[draw].mean(1)), [0.025, 0.975], axis=0).T
    return {
        "hits": hits,
        "meanMs": times.mean(0) / 1e6,
        "p95Ms": np.quantile(times, 0.95, axis=0) / 1e6,
        "cpuMs": raw["cpu"].mean(0) / 1e6,
        "peakBytes": raw["peak"].max(0),
        "totalMs": cycle.mean(0) / 1e6,
        "rate": correct * 1e9 / cycle.mean(0),
        "effect": effect,
        "ci": ci,
        "stable": np.asarray(stable),
        **rules(stable, cycle.sum(0), correct, ci),
    }


def report():
    return {
        "run": 9308,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9269, 9271, 9307)],
        "seed": 930801,
        "layout": "Paired eight-stage savings of shared state reuse over recomputation, then correct-per-second ratios vs direct x and z with reuse.",
    }, grade(m.focus.read(9271), m.focus.read(9269), m.read(9307))


if __name__ == "__main__":
    m.io.save(m.file(9308, "score"), *report())
