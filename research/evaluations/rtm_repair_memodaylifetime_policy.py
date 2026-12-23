"""R8864. Recompute binary decisions from the timed logits alone."""

import numpy as np
import rtm_repair_memodaylifetime_data as data


def policy(scores):
    """Keep the executed order and cancel digit bias before thresholding."""
    if (
        scores.shape != (6, 64, 4, 2, 2)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite logits for two digits under both mappings")
    values = scores.astype(np.float64, copy=False)
    digit_gap = values[..., 0] - values[..., 1]
    margins = digit_gap[..., 0] - digit_gap[..., 1]
    if not np.isfinite(margins).all():
        raise ValueError("Nonfinite binary decision margin")
    return {"pred": (margins > 0).astype(np.int64), "margins": margins}


def report():
    rows = [policy(data.read(n)["scores"]) for n in (8862, 8863)]
    return {
        "run": 8864,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8862, 8863)],
        "arms": data.ARMS,
        "layout": (
            "Model, arm, policy and sequential request in execution order. "
            "Positive margins yield 1 for yes, otherwise 0 for no. "
            "No source choices, timed decisions or outcomes enter the readout."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8864, "policy"), *report())
