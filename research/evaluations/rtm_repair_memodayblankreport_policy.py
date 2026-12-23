"""R8891. Subtract the blank report for the same question, source and order."""

import numpy as np
import rtm_repair_memodayblankreport_data as data
import rtm_repair_memodaybulletin_data as bulletin
from rtm_repair_memodaynotice_policy import _margin


def policy(scores, display, margins):
    """Apply unit-weight offsets to both possible source instructions."""
    if (
        scores.shape != (6, 64, 2, 2, 2)
        or scores.dtype.kind != "f"
        or not np.isfinite(scores).all()
        or not np.array_equal(scores[0, :, 0], scores[0, :, 1])
    ):
        raise ValueError("Expected six blank branches with a repeated direct reading")
    if (
        display.shape != (64, 4)
        or display.dtype.kind not in "iu"
        or not np.isin(display, [0, 1]).all()
    ):
        raise ValueError("Expected one binary display flag per report pair")
    if (
        margins.shape != (64, 4, 2, 4)
        or margins.dtype.kind != "f"
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Expected four original readers and both source instructions")

    blank = _margin(scores)
    by_order = np.take_along_axis(blank, display[None], axis=-1)
    # Direct and off each share one branch between source instructions.
    branches = np.array([[0, 0], [1, 1], [2, 3], [4, 5]])
    offset = by_order[branches].transpose(2, 0, 1, 3)
    adjusted = margins.astype(np.float64, copy=False) - offset
    if not np.isfinite(adjusted).all():
        raise ValueError("Invalid blank-adjusted margin")
    return {
        "pred": (adjusted > 0).astype(np.int64),
        "margins": adjusted,
        "offset": offset,
    }


def report():
    display = data.read(8887)["display"]
    original = bulletin.read(8877)["margins"][:, :, :4]
    rows = [
        policy(data.read(n)["scores"], display, original[model])
        for model, n in enumerate((8889, 8890))
    ]
    return {
        "run": 8891,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8877, 8887, 8889, 8890)],
        "layout": (
            "Model, policy, reader (direct, off, internal, explicit), source and report pair. "
            "Offset is the blank margin matched by display order and instruction. "
            "Margins are original minus offset. Strictly positive gives 1."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8891, "policy"), *report())
