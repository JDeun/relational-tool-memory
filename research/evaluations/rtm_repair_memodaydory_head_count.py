"""Dense operation and logical array counts for one right-padded Dory batch."""

from math import prod
from numbers import Integral


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"Expected a positive integer for {name}")
    # Preserve exact counts even when a caller supplies a fixed-width scalar.
    return int(value)


def costs(
    *,
    b=2,
    t=64,
    h=8,
    n=96,
    d=64,
    f=32,
    m=3,
    block=2,
    width=4,
    hidden=3072,
    mid=12288,
    unique=None,
):
    """Count explicit dense MACs and individual arrays, without timing a model.

    b,t are batch size and padded time. h distinct key/query heads of width d
    feed n value heads of width f. Each token supplies m updates. The projection
    comparison assumes one distinct retained endpoint per sequence.
    """
    config = {
        name: _positive(name, value)
        for name, value in (
            ("b", b),
            ("t", t),
            ("h", h),
            ("n", n),
            ("d", d),
            ("f", f),
            ("m", m),
            ("block", block),
            ("width", width),
            ("hidden", hidden),
            ("mid", mid),
        )
    }
    b, t, h, n, d, f, m, block, width, hidden, mid = config.values()
    if n % h:
        raise ValueError("Value heads must be a multiple of key heads")
    unique = b * t if unique is None else _positive("unique", unique)
    if not b <= unique <= b * t:
        raise ValueError("Expected b <= unique <= b*t")
    config["unique"] = unique
    updates = t * m
    copies = n // h

    def kernel(grouped, queries):
        # Parallel repeats normalized K and Q for each value head. Grouped
        # computes K K' and Q K' once per distinct head, then broadcasts.
        heads = h if grouped else n
        working = min(block, max(1, h - 1)) if grouped else n
        per_head = (n + 1) // 2 if h == 1 else copies
        expanded = working * per_head if grouped else n
        # Grouped decay is formed on the token clock. Only the weighted
        # triangular system spans both Householder axes after broadcast.
        batch_axes = [b, working, per_head] if grouped else [b, n]
        decay_shape = batch_axes + ([t, t] if grouped else [updates, updates])
        system_shape = batch_axes + [updates, updates]
        gram = b * heads * updates * updates * d
        read = b * heads * queries * updates * d
        return {
            "queriesPerSequence": queries,
            "headBlocks": (heads + working - 1) // working,
            "maxValueHeadsPerBlock": expanded,
            "keyGramMACs": gram,
            "queryKeyMACs": read,
            "dotMACs": gram + read,
            # This dense multiplication follows value-specific weighting.
            "attentionResidualMACs": b * n * queries * updates * f,
            "keyElements": b * heads * updates * d,
            "queryElements": b * heads * queries * d,
            "valueElements": b * n * updates * f,
            "maxGramElements": b * working * updates * updates,
            "maxQueryKeyElements": b * working * queries * updates,
            "maxDecayDistanceShape": decay_shape,
            "maxDecayDistanceElements": prod(decay_shape),
            "maxTriangularMatrixShape": system_shape,
            "maxTriangularMatrixElements": prod(system_shape),
            "maxResidualElements": b * expanded * updates * f,
            "maxWeightedAttentionElements": b * expanded * queries * updates,
            # All updates are needed even when reading only the last query.
            "triangularSystems": b * n,
            "systemSize": updates,
            "rhsColumns": f,
        }

    def projections(rows):
        gate = rows * hidden * (n * f)
        mlp = rows * hidden * mid
        return {
            "z50": gate,
            "out50": gate,
            "up51": mlp,
            "down51": mlp,
            "total": 2 * (gate + mlp),
        }

    channels = m * n * f + m * h * d + h * d
    return {
        "config": config,
        "parallel": kernel(False, t),
        "grouped": kernel(True, t),
        "lastQuery": kernel(True, 1),
        "convolution": {
            "vkqChannels": channels,
            "paddedElements": b * (t + width - 1) * channels,
            "outputElements": b * t * channels,
            "expandedProductMaxElements": b * t * channels * width,
            "tapProductMaxElements": b * t * channels,
        },
        "projections": {
            "fullMACs": projections(unique),
            "endpointMACs": projections(b),
            "avoidableMACs": projections(unique - b),
        },
        "scope": [
            "One dense multiply-accumulate counts as one MAC, including masked positions.",
            "The last query retains every key, value and triangular solve. Query elements refer to rows used in the dot product.",
            "Array counts are logical elements of individual tensors. They do not give process peak RSS or throughput.",
            "No savings are assigned to loop conditioning, final normalization, reductions, solves or other projections.",
        ],
    }
