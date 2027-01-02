"""Independently check Recall's strict accuracy and repeated resource gates."""

import math

import numpy as np

_DIRECT = (0, 3, 4, 7, 8)
_CANDIDATE = 2
_ARMS = range(10)


def _array(data, shape, dtype):
    if not isinstance(data, np.ndarray) or data.shape != shape or data.dtype != dtype:
        raise ValueError("Invalid Recall input shape or dtype")
    return data.tolist()


def _check(key, value, expected):
    if type(value) is not type(expected):
        raise ValueError(f"Unexpected type at {key}")
    if isinstance(expected, list):
        if len(value) != len(expected):
            raise ValueError(f"Unexpected length at {key}")
        for i, (actual, wanted) in enumerate(zip(value, expected, strict=True)):
            _check(f"{key}[{i}]", actual, wanted)
    elif isinstance(expected, float):
        # NumPy can interpolate after conversion to seconds. Only allow
        # roundoff here. Every decision uses exact integer totals or maxima.
        if not math.isclose(value, expected, rel_tol=2e-15):
            raise ValueError(f"Unexpected value at {key}")
    elif value != expected:
        raise ValueError(f"Unexpected value at {key}")


def _hits(scores, truth, slots):
    counts = [[0] * 8 for _ in _ARMS]
    for arm in _ARMS:
        for batch in range(8):
            for pair in range(4):
                scenario = slots[batch][pair] // 4
                for side in (0, 1):
                    score = scores[arm][batch][pair][side]
                    if not math.isfinite(score):
                        raise ValueError("Nonfinite Recall score")
                    if (score > 0) == truth[batch][pair][side]:
                        counts[arm][scenario] += 1
    return counts


def _resources(ns, peak, baseline, hits):
    metrics = {
        key: []
        for key in (
            "totalNs",
            "peakBytes",
            "extraBytes",
            "seconds",
            "perCorrect",
            "medianSeconds",
            "p95Seconds",
            "peakMiB",
            "extraMiB",
        )
    }
    for rep in range(3):
        for matrix in metrics.values():
            matrix.append([])
        for arm in _ARMS:
            durations = sorted(ns[rep][arm])
            maxima = peak[rep][arm]
            starts = baseline[rep][arm]
            extra = [p - b for p, b in zip(maxima, starts, strict=True)]
            if durations[0] <= 0 or min(starts) < 0 or min(extra) < 0:
                raise ValueError("Invalid timing or memory counters")
            total = sum(durations)
            seconds = total / 1_000_000_000
            metrics["totalNs"][rep].append(total)
            metrics["peakBytes"][rep].append(max(maxima))
            metrics["extraBytes"][rep].append(max(extra))
            metrics["seconds"][rep].append(seconds)
            metrics["perCorrect"][rep].append(
                seconds / hits[arm] if hits[arm] else None
            )
            # Eight samples, zero-based linear percentile positions 3.5 and 6.65.
            metrics["medianSeconds"][rep].append(
                (durations[3] + durations[4]) / 2_000_000_000
            )
            metrics["p95Seconds"][rep].append(
                (7 * durations[6] + 13 * durations[7]) / 20_000_000_000
            )
            metrics["peakMiB"][rep].append(max(maxima) / 1048576)
            metrics["extraMiB"][rep].append(max(extra) / 1048576)
    return metrics


def verify(raw, yes, layout, saved):
    """Check saved JSON without using the scorer or its vectorized reductions."""
    try:
        scores = _array(raw["scores"], (10, 8, 4, 2), np.float32)
        ns, peak, baseline = (
            _array(raw[key], (3, 10, 8), np.int64) for key in ("ns", "peak", "baseline")
        )
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Missing raw Recall counters") from error
    truth = _array(yes, (8, 4, 2), np.bool_)
    slots = _array(layout, (8, 4), np.int64)
    if sorted(i for row in slots for i in row) != list(range(32)):
        raise ValueError("Expected a permutation of 32 slots")
    counts = _hits(scores, truth, slots)
    hits = [sum(row) for row in counts]
    metrics = _resources(ns, peak, baseline, hits)
    best = min(_DIRECT, key=lambda i: (-hits[i], sum(sum(r[i]) for r in ns), i))
    candidate = _CANDIDATE
    gates = {
        "accuracy": all(hits[candidate] > hits[i] for i in _ARMS if i != candidate),
        "robust": all(
            hits[candidate] - counts[candidate][j] > hits[best] - counts[best][j]
            for j in range(8)
        ),
    }
    for gate, name in (
        ("time", "totalNs"),
        ("peak", "peakBytes"),
        ("extra", "extraBytes"),
    ):
        gates[gate] = all(
            row[candidate] < row[i] for row in metrics[name] for i in _DIRECT
        )
    expected = {
        "hits": hits,
        "bestDirect": best,
        **metrics,
        **gates,
        "superior": all(gates.values()),
    }
    if not isinstance(saved, dict) or not saved:
        raise ValueError("Expected saved Recall metrics")
    for name, answer in expected.items():
        if name not in saved:
            raise ValueError(f"Missing {name}")
        _check(name, saved[name], answer)
    return True
