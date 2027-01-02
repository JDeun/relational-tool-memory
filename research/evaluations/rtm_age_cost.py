"""R1037. Compare wall time and persistent state for matched fixed-prior filters."""

import os
import platform
import sys
from time import perf_counter_ns

import numpy as np
import rtm_age_score as score
import torch

source = score.forecast
plan, b = source.plan, source.b


def measure(initial, rows, ledger):
    converted = [
        (obs.numpy(), base.numpy(), point, reported)
        for obs, base, point, reported in rows
    ]
    n = len(rows)
    a, d = source.age.baseline(n)
    h = np.array([[source.age.hazard(a), source.age.hazard(d)]])
    old = source.study.data.lane

    def dense():
        return old(initial, rows, ledger)[0]

    def explicit():
        model = plan.select.state(initial)
        return source.age.filter_age(
            (model.fixed + model.waiting).numpy(),
            model.entry.sum(0)[0].numpy(),
            converted,
            ledger,
            model.error,
            h,
        )[0]

    times = [[], []]
    drift = 0.0
    for i in range(-1, 10):
        preds = {}
        for idx in (0, 1) if i % 2 == 0 else (1, 0):
            fn = (dense, explicit)[idx]
            start = perf_counter_ns()
            preds[idx] = fn()
            elapsed = perf_counter_ns() - start
            if i >= 0:
                times[idx].append(elapsed)
        np.testing.assert_allclose(preds[0], preds[1], atol=1e-10, rtol=0)
        drift = max(drift, float(np.abs(preds[0] - preds[1]).max()))
    original, new = np.median(times, axis=1)
    return {
        "denseNs": times[0],
        "ageNs": times[1],
        "ratio": float(new / original),
        "maxError": drift,
    }


def report():
    env = {
        k: os.environ[k]
        for k in (
            "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
        )
    }
    assert torch.get_num_threads() == 1 and set(env.values()) == {"1"}
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    entries, key = source.trial.load()
    saved = b.fresh.read(source.PATH)
    assert score.digest(saved) == score.SOURCE and key == saved["pairedSource"]
    stats = {}
    for i, v in enumerate(source.trial.versions):
        entry = entries[str(v)]
        g = int(np.flatnonzero(entry["matched"])[0])
        with source.trial.rep.active(v):
            row = next(
                r
                for j, r in enumerate(
                    plan.select.initial_states(weights, entry, i % 4, [True] * 16, 1)
                )
                if j == g
            )
        assert len(row[1]) == 64 and len(row[2]) == 8
        stats[str(v)] = measure(*row) | {"index": g}
        print(v, file=sys.stderr, flush=True)
    ratios = [v["ratio"] for v in stats.values()]
    k = len(weights.prior)
    assert k == 99 and len(ratios) == 16
    dense = 8 * k * k + 3 * k
    age = 3 * 64 * k + 2 * k
    return {
        "run": 1037,
        "newTargets": 0,
        "source": score.SOURCE,
        "paths": stats,
        "environment": env,
        "runtime": [
            platform.system(),
            platform.machine(),
            platform.python_version(),
            torch.__version__,
            np.__version__,
        ],
        "denseState": dense,
        "ageState": age,
        "stateRatio": age / dense,
        "medianRatio": float(np.median(ratios)),
        "minRatio": min(ratios),
        "maxRatio": max(ratios),
        "faster": sum(v < 1 for v in ratios),
        "pass": bool(age / dense < 0.5 and np.median(ratios) < 1),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
