"""R8865. Score four successive requests including the first prefix build."""

import numpy as np
import rtm_repair_memodaylifetime_data as data
from rtm_repair_memodayonestate_score import _codes

SEED = 886003
SHAPE = (6, 64, 4)
DIRECT, REBUILD, REUSE, _, _, FUSED = range(6)


def _interval(wall):
    """Resample whole bilingual families and take the ratio of their total times."""
    grouped = wall[:, [REBUILD, REUSE]].reshape(2, 2, 32, 8).sum(-1)
    draws = np.random.default_rng(SEED).integers(32, size=(4096, 32))
    totals = grouped[:, :, draws].sum(-1)
    savings = 1 - totals[:, 1] / totals[:, 0]
    return np.quantile(savings, (0.025, 0.975), axis=-1).T


def _resources(raw, hits, drift):
    def measurements(key):
        x = np.stack([r[key] for r in raw])
        if (
            x.shape != (2, *SHAPE)
            or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()
            or (x < 0).any()
        ):
            raise ValueError(f"Invalid measurement {key}")
        return x

    wall = measurements("wallMs").astype(np.float64, copy=False)
    if (wall <= 0).any():
        raise ValueError("Nonpositive request duration")
    total = wall.sum((-1, -2))
    latency = np.stack(
        [
            np.quantile(x, (0.5, 0.95), axis=(-2, -1), method="linear")
            for x in (wall[..., :1], wall[..., 1:], wall)
        ],
        axis=-1,
    ).transpose(1, 2, 3, 0)
    peak = measurements("peakExtra").max((-1, -2))
    ci = _interval(wall)
    counters = np.stack([r["mJ"] for r in raw])
    if counters.shape != (2, 6, 8, 2) or counters.dtype.kind not in "iu":
        raise ValueError("Expected eight energy counter intervals per arm")
    start, end = np.moveaxis(counters, -1, 0)
    valid = ((start >= 0) & (end > start)).all(-1)
    mj = np.full((2, 6), -1, dtype=np.int64)
    mj[valid] = (end[valid] - start[valid]).sum(-1)
    energy = np.where(valid, mj / 1000, -1.0)
    available = valid & (hits > 0)
    goodput = hits * 1000 / total

    def energy_below(other, percent):
        # Compare exact mJ per correct answer before converting to floating point.
        return (
            available[:, REUSE]
            & available[:, other]
            & (
                100 * mj[:, REUSE] * hits[:, other]
                <= percent * mj[:, other] * hits[:, REUSE]
            )
        )

    p95 = latency[:, :, 2, 1]
    passed = (
        (drift[:, REUSE] == 0)
        & (5 * total[:, REUSE] <= 4 * total[:, REBUILD])
        & (ci[:, 0] > 0)
        & energy_below(REBUILD, 85)
        & (20 * p95[:, REUSE] <= 21 * p95[:, REBUILD])
        & (20 * peak[:, REUSE] <= 21 * peak[:, REBUILD])
    )
    fused = (drift[:, FUSED] <= 2) & (5 * total[:, FUSED] <= 4 * total[:, REBUILD])
    direct = (
        (hits[:, REUSE] > hits[:, DIRECT])
        & (goodput[:, REUSE] > goodput[:, DIRECT])
        & (p95[:, REUSE] <= p95[:, DIRECT])
        & (peak[:, REUSE] <= peak[:, DIRECT])
        & energy_below(DIRECT, 100)
    )
    return {
        "wallMs": total,
        "cumulativeMs": wall.sum(-2).cumsum(-1),
        "wallQuantile": latency,
        "cpuMs": measurements("cpuMs").sum((-1, -2), dtype=np.float64),
        "peak": peak,
        "cachePeak": measurements("cacheBytes").max((-1, -2)),
        "storagePeak": measurements("storageBytes").max((-1, -2)),
        "basePeak": measurements("baseBytes").max((-1, -2)),
        "reservedPeak": measurements("reserved").max((-1, -2)),
        "tokens": measurements("tokens").sum((-1, -2)),
        "forwards": measurements("forwards").sum((-1, -2)),
        "energyJ": energy,
        "joulesPerCorrect": np.divide(
            energy, hits, out=np.full((2, 6), -1.0), where=available
        ),
        "goodput": goodput,
        "throughput": 256000 / total,
        "savings": 1 - total / total[:, REBUILD, None],
        "ci": ci,
        "passed": passed,
        "fusedPass": fused,
        "directWin": direct,
    }


def summarize(raw, ep, lock, truth):
    """Score execution-order responses against the corresponding report positions."""
    choice = _codes(ep["choice"], (64,), 2)
    sequence = _codes(ep["sequence"], (64, 4), 4)
    if not (np.sort(sequence, axis=1) == np.arange(4)).all():
        raise ValueError("Each sequence must include every request once")
    source = _codes(truth["source"], (64,), 2)
    reports = _codes(truth["truth"], (64, 4, 2), 2)
    target = _codes(truth["target"], (64, 4), 2)
    p = np.arange(64)
    np.testing.assert_array_equal(target, reports[p, :, source])
    pred = _codes(lock["pred"], (2, *SHAPE), 2)
    timed = _codes(np.stack([r["pred"] for r in raw]), pred.shape, 2)
    raw_drift = (timed != pred).sum((-1, -2))
    if raw_drift.any():
        raise ValueError("Timed predictions disagree with decoded decisions")
    drift = (pred != pred[:, REBUILD, None]).sum((-1, -2))
    expected = np.take_along_axis(target, sequence, axis=1)
    selected = np.take_along_axis(reports[p, :, choice], sequence, axis=1)
    hits = (pred == expected).sum((-1, -2))
    return {
        "target": target,
        "correctSources": np.asarray((choice == source).sum()),
        "hits": hits,
        "fidelity": (pred == selected).sum((-1, -2)),
        "drift": drift,
        "rawDrift": raw_drift,
        **_resources(raw, hits, drift),
    }


def report():
    ep, qwen, gemma, lock = map(data.read, range(8861, 8865))
    return {
        "run": 8865,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8860, 8865)],
        "arms": data.ARMS,
        "seed": SEED,
        "layout": (
            "Model by arm. Target in original order. Hits use true source, fidelity "
            "uses selected report. Drift counts changes from rebuild. Time in ms, "
            "cumulative totals through each request across all policies, latency "
            "quantiles p50/p95 for first, later and all requests. Peak bytes, "
            "questions/s and correct/s. Missing energy or undefined J/correct is -1. "
            "Savings relative to rebuild, paired interval for reuse. Separate gates "
            "for reuse, fused and reuse over direct per model."
        ),
    }, summarize((qwen, gemma), ep, lock, data.labels())


if __name__ == "__main__":
    data.io.save(data.file(8865, "score"), *report())
