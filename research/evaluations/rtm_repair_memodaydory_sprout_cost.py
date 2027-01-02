"""Score fixed two-read decisions and a full, unmodified replay on disagreement.

Row-layer counts and the busiest pending batch are logical work proxies. These
counts do not measure wall time or memory consumption.
"""

from collections.abc import Mapping

import numpy as np

STAGED = ("base", "write", "reverse", "virtual")
JOINT_AT_28 = 1862


def _array(x, dtype, shape=(8, 8)):
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != dtype
        or x.shape != shape
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite {dtype} array of shape {shape}")


def _count(value):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool):
        raise TypeError("Expected integer hit counts")
    return int(value)


def _previous(past):
    if not isinstance(past, Mapping):
        raise TypeError("Expected earlier named direct scores")
    result = {}
    for name, entry in past.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(entry, Mapping)
            or "hits" not in entry
            or "omissionHits" not in entry
        ):
            raise ValueError("Invalid earlier comparison")
        hits = _count(entry["hits"])
        counts = entry["omissionHits"]
        if not isinstance(counts, (list, tuple, np.ndarray)) or np.shape(counts) != (
            8,
        ):
            raise ValueError("Expected eight earlier omission counts")
        omitted = [_count(v) for v in counts]
        if (
            not 0 <= hits <= 64
            or any(not (0 <= v <= 56 and 0 <= hits - v <= 8) for v in omitted)
            or sum(omitted) != 7 * hits
        ):
            raise ValueError("Inconsistent earlier hit counts")
        result[name] = {"hits": hits, "omissionHits": omitted}
    return result


def _record(correct, write, pending, layout):
    hits = int(correct.sum())
    scenario = correct.sum(axis=1)
    result = {
        "hits": hits,
        "both": int(correct.reshape(32, 2).all(axis=1).sum()),
        "scenarioHits": scenario.tolist(),
        "omissionHits": (hits - scenario).tolist(),
        "writeGains": int((write & ~correct).sum()),
        "writeLosses": int((~write & correct).sum()),
    }
    if pending is not None:
        # Each layout slot identifies two adjacent scenario-order endpoints.
        by_batch = pending.reshape(32, 2)[layout].sum(axis=(1, 2))
        count = int(by_batch.sum())
        result.update(
            early=64 - count,
            earlyHits=int((correct & ~pending).sum()),
            pending=count,
            pendingByBatch=by_batch.tolist(),
            maxPending=int(by_batch.max()),
            rowLayers=2 * 64 + 52 * count,
        )
    return result


def summarize(early, margin, y, past, layout):
    """Require strict held-scenario dominance and both logical resource screens."""
    _array(margin, np.float32)
    _array(y, np.bool_)
    _array(layout, np.int64, (8, 4))
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Expected a permutation of 32 physical pair slots")
    previous = _previous(past)
    if not isinstance(early, Mapping) or set(early) != set(STAGED):
        raise ValueError("Expected all four staged arms")
    predictions, pending = {}, {}
    for name in STAGED:
        pair = early[name]
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("Expected a (joint, late) tuple")
        joint, late = pair
        _array(joint, np.float64)
        _array(late, np.float64)
        if not np.array_equal(joint, early["base"][0]):
            raise ValueError("All arms must share the same joint read")
        positive = (joint > 0) & (late > 0)
        negative = (joint < 0) & (late < 0)
        pending[name] = ~(positive | negative)
        predictions[name] = np.where(pending[name], margin > 0, positive)
    predictions.update(
        joint=early["base"][0] > 0, late=early["base"][1] > 0, unmodified=margin > 0
    )
    write = predictions["write"] == y
    arms = {
        name: _record(bits == y, write, pending.get(name), layout)
        for name, bits in predictions.items()
    }
    controls = {k: v for k, v in arms.items() if k != "write"}
    controls.update({f"past:{k}": v for k, v in previous.items()})
    candidate = arms["write"]
    full = {k: candidate["hits"] - v["hits"] for k, v in controls.items()}
    omitted = {
        k: [
            a - b
            for a, b in zip(candidate["omissionHits"], v["omissionHits"], strict=True)
        ]
        for k, v in controls.items()
        if k != "reverse"
    }
    full_gap = min(full.values())
    gaps = [min(column) for column in zip(*omitted.values(), strict=True)]
    matched = (arms["base"], arms["virtual"])
    gates = {
        "accuracy": full_gap > 0,
        "robust": min(gaps) > 0,
        "fewerPending": all(candidate["pending"] < v["pending"] for v in matched),
        "lowerRowLayers": candidate["rowLayers"] < JOINT_AT_28,
        "lowerMaxPendingProxy": all(
            candidate["maxPending"] < v["maxPending"] for v in matched
        ),
    }
    return {
        "arms": arms,
        "past": previous,
        "fullGaps": full,
        "fullGap": full_gap,
        "omissionGapsByDirect": omitted,
        "omissionGaps": gaps,
        "jointAt28RowLayers": JOINT_AT_28,
        **gates,
        "passed": all(gates.values()),
    }
