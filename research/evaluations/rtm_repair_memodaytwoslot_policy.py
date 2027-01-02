"""R8908. Lock two-slot report predictions independently of the routing diagnostic."""

import numpy as np
import rtm_repair_memodaytwoslot_data as data
from rtm_repair_memodaynotice_policy import _margin

METHODS = ("internal", "explicit", "external", "swapped", "neutral")


def policy(scores, math_scores, cosine, median):
    """Decode one backbone, preserving the product-first code on both tasks."""
    for x, shape in (
        (scores, (64, 20, 4, 2, 2)),
        (math_scores, (64, 20, 8)),
        (cosine, (32, 20, 2, 2)),
        (median, (2, 2, 8)),
    ):
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("Expected complete finite diagnostics and thresholds")

    raw = _margin(scores)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite report margins")
    # Neutral has no source instructions. Its one state serves all four codes.
    methods = raw[:, :16].reshape(64, 4, 4, 4)
    neutral = np.broadcast_to(raw[:, None, 16:17], (64, 1, 4, 4))
    margins = np.concatenate((methods, neutral), axis=1)
    i = np.arange(64)
    cuts = median[i // 32, i % 2]
    threshold = cuts[:, [2, 3, 1, 2, 1], None, None]
    return {
        "pred": (margins > threshold).astype(np.int64),
        "margins": margins,
        "common": (margins > cuts[:, 2, None, None, None]).astype(np.int64),
        "rebuild": (raw[:, 17:20] > cuts[:, 2, None, None]).astype(np.int64),
        "arithmetic": math_scores.argmax(-1).astype(np.int64, copy=False),
        "route": cosine.argmax(-1).astype(np.int64, copy=False),
    }


def report():
    median = data.read(8905)["median"]
    if median.shape != (2, 2, 2, 8):
        raise ValueError("Expected thresholds for both backbones")
    rows = []
    for model, n in enumerate((8906, 8907)):
        raw = data.read(n)
        rows.append(
            policy(raw["scores"], raw["mathScores"], raw["cosine"], median[model])
        )
    return {
        "run": 8908,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8905, 8906, 8907)],
        "methods": METHODS,
        "arms": data.ARMS,
        "layout": (
            "Model, policy, method, code (twice product plus sport), request. "
            "Pred uses method thresholds and common uses the internal threshold. "
            "Rebuild uses selected, product-flipped and restored internal states. "
            "Arithmetic reports zero-based digits. Route gives the raw cosine winner "
            "by model, pair, state and slot, before overrides. Ties select A."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8908, "policy"), *report())
