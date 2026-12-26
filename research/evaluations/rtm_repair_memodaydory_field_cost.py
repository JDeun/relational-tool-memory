"""Score one exploratory pass in physical batch order, with untimed controls."""

import numpy as np

ARMS = ("base", "write", "reverse", "erase", "reapply", "virtual", "full", "joint")
CANDIDATE = 1
TIMED_DIRECT = (0, 5, 7)


def _array(x, shape, dtype, name):
    if type(x) is not np.ndarray or x.shape != shape or x.dtype != dtype:
        raise ValueError(f"Expected {dtype} {shape} for {name}")
    return x


def _decisions(good, candidate, scenario):
    hits = int(good.sum())
    by = [int(good[scenario == i].sum()) for i in range(8)]
    return {
        "hits": hits,
        "both": int(good.reshape(8, 4, 2).all(axis=2).sum()),
        "scenarioHits": by,
        "omissionHits": [hits - count for count in by],
        "candidateFixes": int((candidate & ~good).sum()),
        "candidateLosses": int((~candidate & good).sum()),
    }


def _resources(ns, peak, baseline, pending, good):
    # Python integers preserve strict comparisons even for sums beyond int64.
    times = sorted(map(int, ns))
    total = sum(times)
    hits = int(good.sum())
    exits = ~pending
    return {
        "exits": int(exits.sum()),
        "exitsByBatch": exits.sum(axis=1).tolist(),
        "exitHits": int((exits & good).sum()),
        "pending": int(pending.sum()),
        "pendingByBatch": pending.sum(axis=1).tolist(),
        "totalNs": total,
        "seconds": total / 1e9,
        "medianSeconds": (times[3] + times[4]) / 2e9,
        # Linear interpolation at position 0.95 * (8 - 1) = 6.65.
        "p95Seconds": (7 * times[6] + 13 * times[7]) / 20e9,
        "perCorrect": total / 1e9 / hits if hits else None,
        "peakBytes": int(peak.max()),
        "extraBytes": int((peak - baseline).max()),
    }


def summarize(z, y, layout, extra):
    """Apply strict accuracy and cost gates without treating batches as scenarios.

    candidateFixes counts endpoints only write got right versus that score's
    arm. candidateLosses counts the reverse. Timed perCorrect is in seconds.
    The reapply and full arms are diagnostics. Untimed controls participate
    in accuracy and omissions only. No timing repeats are inferred.
    """
    if not isinstance(z, dict) or not isinstance(extra, dict) or not extra:
        raise ValueError("Expected captures and nonempty untimed controls")
    if any(not isinstance(k, str) or not k or k in ARMS for k in extra):
        raise ValueError("Untimed controls need distinct nonempty names")
    _array(y, (8, 8), np.bool_, "y")
    _array(layout, (8, 4), np.int64, "layout")
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Expected a permutation of 32 pair IDs")
    scenario = np.repeat(layout // 4, 2, axis=1)
    bits, pending = (
        _array(z.get(k), (8, 8, 8), np.bool_, k) for k in ("bits", "pending")
    )
    ns, baseline, peak = (
        _array(z.get(k), (8, 8), np.int64, k) for k in ("ns", "baseline", "peak")
    )
    if (ns <= 0).any() or (baseline <= 0).any() or (peak < baseline).any():
        raise ValueError("Invalid duration or resident memory")

    candidate = bits[CANDIDATE] == y
    scores = {}
    for j, name in enumerate(ARMS):
        good = bits[j] == y
        scores[name] = {
            **_decisions(good, candidate, scenario),
            **_resources(ns[j], peak[j], baseline[j], pending[j], good),
        }
    for name in sorted(extra):
        other = _array(extra[name], (8, 8), np.bool_, name) == y
        scores[name] = _decisions(other, candidate, scenario)

    ours = scores[ARMS[CANDIDATE]]
    timed = [ARMS[j] for j in TIMED_DIRECT]
    direct = timed + sorted(extra)
    comparisons = direct + ["reverse", "erase"]
    full_gaps = {k: ours["hits"] - scores[k]["hits"] for k in comparisons}
    left = {
        name: [
            ours["omissionHits"][i] - scores[name]["omissionHits"][i] for i in range(8)
        ]
        for name in direct
    }
    gaps = [min(left[name][i] for name in direct) for i in range(8)]
    best = [[name for name in direct if left[name][i] == gaps[i]] for i in range(8)]
    costs = {
        gate: {name: ours[key] < scores[name][key] for name in timed}
        for gate, key in (
            ("time", "totalNs"),
            ("peak", "peakBytes"),
            ("extra", "extraBytes"),
        )
    }
    gates = {
        "accuracy": min(full_gaps.values()) > 0,
        "robust": min(gaps) > 0,
        **{gate: all(checks.values()) for gate, checks in costs.items()},
    }
    return {
        "arms": list(ARMS),
        "candidate": ARMS[CANDIDATE],
        "timedDirect": list(TIMED_DIRECT),
        "direct": direct,
        "scores": scores,
        "fullGaps": full_gaps,
        "leaveOneOut": gaps,
        "leaveOneOutByDirect": left,
        "bestDirectAfterOmission": best,
        "resourcePassByDirect": costs,
        **gates,
        "passed": all(gates.values()),
    }
