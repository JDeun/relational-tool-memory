"""R8857. Lock report judgments before revealing the selected or true source."""

import numpy as np
import rtm_repair_memodaynotice_data as data

METHODS = (
    "direct",
    "off",
    "internal",
    "explicit",
    "copyContrast",
    "explicitContrast",
    "copyBoost",
    "explicitBoost",
)


def _margin(scores):
    """Subtract the digit preference under reversed answer meanings."""
    x = scores.astype(np.float64, copy=False)
    return (x[..., 0, 0] - x[..., 0, 1]) - (x[..., 1, 0] - x[..., 1, 1])


def policy(scores, direct_scores, math_scores):
    """Decode both possible sources using only their diagnostic logits."""
    for values, shape in (
        (scores, (64, 7, 4, 2, 2)),
        (direct_scores, (64, 2, 4, 2, 2)),
        (math_scores, (64, 7, 8)),
    ):
        if (
            values.shape != shape
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected finite diagnostic logits for all policies")
    raw = _margin(scores)
    direct = _margin(direct_scores)
    off = np.broadcast_to(raw[:, :1], direct.shape)
    copy, explicit = raw[:, 1:3], raw[:, 3:5]
    margins = np.stack(
        (
            direct,
            off,
            copy,
            explicit,
            copy - copy[:, ::-1],
            explicit - explicit[:, ::-1],
            2 * copy - copy[:, ::-1],
            2 * explicit - explicit[:, ::-1],
        ),
        axis=1,
    )
    if not np.isfinite(margins).all() or not np.isfinite(raw[:, 5:]).all():
        raise ValueError("Nonfinite diagnostic margins")
    return {
        "pred": (margins > 0).astype(np.int64),
        "margins": margins,
        "arithmetic": math_scores.argmax(-1).astype(np.int64, copy=False),
        "rebuild": (raw[:, 5:7] > 0).astype(np.int64),
    }


def report():
    rows = []
    for n in (8855, 8856):
        raw = data.read(n)
        rows.append(policy(raw["scores"], raw["directScores"], raw["mathScores"]))
    return {
        "run": 8857,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8855, 8856)],
        "methods": METHODS,
        "arms": data.ARMS,
        "layout": (
            "Pred and margins by model, policy, method, source and question. "
            "Positive margins give 1 for yes, otherwise 0 for no. Off repeats the same answer. "
            "Rebuild uses damaged then restored single states. Arithmetic retains the "
            "zero-based winning digit index for all seven branches."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    data.io.save(data.file(8857, "policy"), *report())
