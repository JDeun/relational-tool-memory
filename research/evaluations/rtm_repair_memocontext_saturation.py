"""R7749. Post hoc saturation diagnostics for the frozen context weighting map."""

import numpy as np

SOURCES = (7705, 7706, 7720, 7721, 7738, 7739)


def _matrix(record, key):
    x = np.asarray(record[key])
    if x.ndim != 2 or not x.size or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite floating-point matrix for {key}")
    return x.astype(np.float64, copy=False)


def diagnose(record):
    """Measure variation across displays, retaining each projection's endpoints."""
    h = _matrix(record, "h")
    context = _matrix(record, "frozen_internal_context_weight")
    metric = _matrix(record, "frozen_internal_metric_weight")
    if context.shape != (8, h.shape[1]) or metric.shape[1] != 8:
        raise ValueError("Incompatible context and metric dimensions")
    with np.errstate(over="raise", invalid="raise"):
        scale = np.sqrt(np.maximum((h * h).mean(axis=1, keepdims=True), 1e-12))
        normalized = h / scale
        projection = normalized @ context.T
        code = np.tanh(projection)
        # The feature map is much wider than the eight context coordinates.
        # Reduce disjoint column blocks to keep only one capture in memory.
        extent = 0.0
        for i in range(0, len(metric), 512):
            weight = 1 + 0.5 * np.tanh(code @ metric[i : i + 512].T)
            extent = max(extent, np.ptp(weight, axis=0).max())
        return {
            "minAbs": abs(projection).min(),
            "spread": np.ptp(code, axis=0).max(),
            "weightRange": extent,
            "hRange": np.ptp(normalized, axis=0).max(),
            "lo": projection.min(axis=0),
            "hi": projection.max(axis=0),
        }


def report():
    import rtm_repair_memocontext_data as src

    io, pins = src.io, src.PINS
    rows = []
    for panel, first in (
        (src.previous.previous, 7705),
        (src.previous, 7720),
        (src, 7738),
    ):
        for n, name in enumerate(panel.MODELS, first):
            record = io.load(panel.file(n, name), pins[n])
            if len(record["h"]) != 1024:
                raise ValueError("Expected 1024 displays in every panel")
            rows.append(diagnose(record))
            del record
    result = {}
    for key in rows[0]:
        values = np.stack([row[key] for row in rows])
        result[key] = values.reshape(3, 2, *values.shape[1:])
    return {
        "run": 7749,
        "registration": src.REG,
        "sources": [pins[n] for n in SOURCES],
        "layout": "Post hoc diagnostic in float64. Axes are panel (R7704, R7719, R7737) and backbone (Qwen, Gemma). lo and hi are extrema for eight pre-tanh coordinates. minAbs is the smallest absolute projection. hRange, spread and weightRange are the largest across-display coordinate ranges of normalized hidden states, first tanh activations and final weights respectively.",
    }, result


if __name__ == "__main__":
    import rtm_repair_memocontext_data as src

    src.io.save(src.file(7749, "saturation"), *report())
