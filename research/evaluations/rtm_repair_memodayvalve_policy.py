"""R8898. Read the three masking conditions with unchanged report thresholds."""

import numpy as np
import rtm_repair_memodayvalve_data as data
from rtm_repair_memodaynotice_policy import _margin

METHODS = (
    "direct",
    "plainOff",
    "plainCopy",
    "plainExplicit",
    "gateOff",
    "gateCopy",
    "gateExplicit",
    "inverseOff",
    "inverseCopy",
    "inverseExplicit",
)


def policy(scores, direct_scores, math_scores, cosine, median):
    """Decode report logits independently of the source similarity diagnostic."""
    for x, shape in (
        (scores, (64, 3, 7, 4, 2, 2)),
        (direct_scores, (64, 2, 4, 2, 2)),
        (math_scores, (64, 7, 8)),
        (cosine, (64, 7, 2)),
        (median, (2, 2, 8)),
    ):
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("Invalid diagnostic array or calibration threshold")

    raw = _margin(scores)
    direct = _margin(direct_scores)
    if not np.isfinite(raw).all() or not np.isfinite(direct).all():
        raise ValueError("Invalid report margins")
    # Each mode has off, copy and explicit. Off shares a row between A and B.
    arms = np.array([[0, 0], [1, 2], [3, 4]])
    paired = raw[:, :, arms].reshape(64, 9, 2, 4)
    margins = np.concatenate((direct[:, None], paired), axis=1)
    i = np.arange(64)
    base = median[i // 32, i % 2]
    threshold = base[:, [0, 1, 2, 3, 1, 2, 3, 1, 2, 3]]
    return {
        "pred": (margins > threshold[:, :, None, None]).astype(np.int64),
        "margins": margins,
        "rebuild": (raw[:, 1, 5:7] > base[:, 2, None, None]).astype(np.int64),
        "arithmetic": math_scores.argmax(-1).astype(np.int64, copy=False),
        "route": (cosine[..., 1] > cosine[..., 0]).astype(np.int64),
    }


def report():
    median = data.read(8895)["median"]
    if median.shape != (2, 2, 2, 8):
        raise ValueError("Expected thresholds for both backbones")
    rows = []
    for model, n in enumerate((8896, 8897)):
        raw = data.read(n)
        rows.append(
            policy(
                raw["scores"],
                raw["directScores"],
                raw["mathScores"],
                raw["cosine"],
                median[model],
            )
        )
    return {
        "run": 8898,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8895, 8896, 8897)],
        "methods": METHODS,
        "arms": data.ARMS,
        "layout": (
            "Model, policy, method, source and request. Raw report margins must strictly "
            "exceed the corresponding R8870 threshold. Rebuild uses gated copy for "
            "damaged then restored states. Route is 1 only if cosine B exceeds A. "
            "Arithmetic retains zero-based digit predictions for all seven branches."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8898, "policy"), *report())
