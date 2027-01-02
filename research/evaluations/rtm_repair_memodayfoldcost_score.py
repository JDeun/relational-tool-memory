"""R9173. Test agreement and paired latency at the terminal model operation."""

import numpy as np
import rtm_repair_memodayfoldcost_measure as data


def grade(raw, policy):
    ref = policy["scores"][:, [0, 0, 6, 6, 1, 1, 4]]
    observed = raw["scores"]
    measured = raw["measured"]
    ticks = raw["ticks"]
    if (
        observed.shape != (3, 7, 2, 64, 4)
        or ref.shape != observed.shape
        or measured.shape != (32, 7, 7, 8)
        or ticks.shape != (32, 7, 7, 2, 2)
        or ticks.dtype != np.int64
        or np.any(ticks[..., 1] <= ticks[..., 0])
        or not all(np.isfinite(a).all() for a in (ref, observed, measured))
    ):
        raise ValueError("Invalid terminal observation")
    target = ref[0, :, 0].reshape(7, 32, 8).transpose(1, 0, 2)[:, :, None, :]
    mismatch = ((observed > 0) != (ref > 0)).sum((0, 2, 3, 4)) + (
        (measured > 0) != (target > 0)
    ).sum((0, 2, 3))
    error = np.maximum(
        np.max(np.abs(observed - ref), axis=(0, 2, 3, 4)),
        np.max(np.abs(measured - target), axis=(0, 2, 3)),
    )
    restored = (observed[0] == observed[2]).all((1, 2, 3))
    times = ticks[..., 1] - ticks[..., 0]
    p50, p95 = np.quantile(times, [0.5, 0.95], axis=(0, 2)) / 1e6
    by = times.sum(2)

    def compare(sample):
        return sample[..., :6:2, :] / sample[..., 1::2, :]

    total = by.sum(0)
    ratio = compare(total)
    draw = np.random.default_rng(917305).integers(32, size=(4096, 32))
    ci = np.moveaxis(
        np.quantile(compare(by[draw].sum(1)), [0.025, 0.975], axis=0), 0, -1
    )
    reproducible = (mismatch == 0) & (error <= 1e-4) & restored
    passed = (
        reproducible[:6:2]
        & reproducible[1::2]
        & (ratio >= 1.05).all(1)
        & (ci[..., 0] > 1).all(1)
        & (p95[1::2, 0] <= p95[:6:2, 0] * 1.05)
    )
    return {
        "seconds": total / 1e9,
        "p50": p50,
        "p95": p95,
        "ratio": ratio,
        "ci": ci,
        "maxError": error,
        "mismatch": mismatch,
        "restored": restored,
        "passed": passed,
    }


def report():
    return {
        "run": 9173,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (9159, 9172)],
        "seed": 917305,
        "arms": data.ARMS,
        "layout": "Wall and process CPU. Total seconds across 224 eight-action requests per method. Latency per request in milliseconds. Original over folded time by pair, with 95% paired intervals over policies. Error, mismatch and exact restoration by method. Tests apply only to this cached computation.",
    }, grade(data.read(9172), data.source.read(9159))


if __name__ == "__main__":
    data.io.save(data.file(9173, "score"), *report())
