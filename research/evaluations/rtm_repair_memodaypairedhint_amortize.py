"""Descriptive post hoc setup amortization for R8957–58 and R8960."""

import json

import numpy as np
import rtm_repair_memodaypairedhint_data as data

INTERNAL = 3
CONTROLS = (0, 6, 1, 2)


def _ns(intervals):
    # Restore the native clock unit before summing. Keep products in Python ints.
    if intervals.dtype.kind not in "fiu" or not np.isfinite(intervals).all():
        raise ValueError("Invalid timing")
    ns = [round(ms * 1_000_000) for ms in intervals.ravel().tolist()]
    if min(ns) <= 0:
        raise ValueError("Expected positive timing intervals")
    return sum(ns)


def _mj(counters):
    if counters.dtype.kind not in "iu":
        raise ValueError("Expected integer energy counters")
    pairs = counters.reshape(-1, 2).tolist()
    if not all(0 <= start < end for start, end in pairs):
        raise ValueError("Missing or nonincreasing energy counter")
    return sum(end - start for start, end in pairs)


def _first_sustained(slope, fixed, strict):
    """Smallest K >= 1 with slope*K >= fixed forever, using > for time."""
    # The two sides are integral. Increase the bound before ceiling division.
    bound = fixed + int(strict)
    if slope < 0 or (slope == 0 and bound > 0):
        return None
    if bound <= 0:
        return 1
    return (bound + slope - 1) // slope


def _compare(costs, setup, hits, control, *, strict):
    # Compare total cost per correct by multiplying each side by the other
    # path's hits per batch. The common positive batch count cancels.
    candidate = costs[INTERNAL] * hits[control]
    baseline = costs[control] * hits[INTERNAL]
    initial = setup * hits[control]
    other_initial = setup * hits[INTERNAL] if 1 <= control <= 5 else 0
    first = _first_sustained(baseline - candidate, initial - other_initial, strict)
    return first, {
        "one": (candidate + initial) / (baseline + other_initial),
        "ten": (10 * candidate + initial) / (10 * baseline + other_initial),
        "steadyState": candidate / baseline,
    }


def summarize(raw, hits):
    for key, shape in (
        ("wallMs", (7, 64, 4)),
        ("mJ", (7, 8, 2)),
        ("setupMs", (64,)),
        ("setupMJ", (2,)),
    ):
        if raw[key].shape != shape:
            raise ValueError(f"Invalid {key} shape")
    if (
        hits.shape != (7,)
        or hits.dtype.kind not in "iu"
        or np.any((hits <= 0) | (hits > 256))
    ):
        raise ValueError("Expected positive hit counts up to 256")
    hits = hits.tolist()
    times = [_ns(x) for x in raw["wallMs"]]
    energy = [_mj(x) for x in raw["mJ"]]
    setup_ns, setup_mj = _ns(raw["setupMs"]), _mj(raw["setupMJ"])
    comparisons = {}
    for k in CONTROLS:
        time_from, time_ratios = _compare(times, setup_ns, hits, k, strict=True)
        energy_from, energy_ratios = _compare(energy, setup_mj, hits, k, strict=False)
        comparisons[data.ARMS[k]] = {
            "controlHits": hits[k],
            "firstSustainedBatch": (
                None
                if time_from is None or energy_from is None
                else max(time_from, energy_from)
            ),
            "timeFromBatch": time_from,
            "energyFromBatch": energy_from,
            "timePerCorrectRatio": time_ratios,
            "joulesPerCorrectRatio": energy_ratios,
        }
    return {
        "setupMs": setup_ns / 1_000_000,
        "setupJ": setup_mj / 1000,
        "internalHits": hits[INTERNAL],
        "comparisons": comparisons,
    }


def main():
    hits = data.read(8960)["hits"]
    if hits.shape != (2, 7):
        raise ValueError("Expected hit counts for both models")
    result = {
        "analysis": "Descriptive post hoc arithmetic, not a production forecast.",
        "runs": [8957, 8958, 8960],
        "layout": (
            "Each repeated 256-request batch has identical serving costs and hits. "
            "Internal, late and prototype each pay the same reference setup once. "
            "Ratios divide internal cost per correct by control cost per correct "
            "after one batch, ten batches and in the limit. The threshold is the "
            "first integer batch count from which time per correct stays strictly "
            "lower and GPU J per correct stays no higher. Null means never. "
            "Costs exclude report verification and tool wait time."
        ),
        "models": {
            name: summarize(data.read(8957 + i), hits[i])
            for i, name in enumerate(data.MODELS)
        },
    }
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
