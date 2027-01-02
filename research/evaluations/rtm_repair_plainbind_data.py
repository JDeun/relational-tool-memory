"""R7030. Use the short selector for every read, including the internal write."""

import numpy as np
import rtm_repair_rolepanel_data as parent

io, PINS, MODELS = parent.io, parent.PINS, parent.MODELS
REG = "0e6906d69b2fada40ce7d319fbfa82536fd3a43e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-plainbind-{label}.json"


DEST = file(7030, "data")


def short_coefficients(coef):
    """Use the short-selector slopes for both new shared and disabled reads."""
    if (
        coef.shape != (2, 7, 4)
        or not np.isfinite(coef).all()
        or coef[:, [3, 5], :2].any()
        or coef[:, 5, 3].any()
    ):
        raise ValueError("Expected short-selector calibration")
    out = coef.copy()
    for source, col in [(0, 0), (2, 1)]:
        out[:, source] = 0
        out[:, source, col] = coef[:, 3, 2]
        out[:, source, 3] = coef[:, 3, 3]
        target = 1 if source == 0 else 4
        out[:, target] = 0
        out[:, target, col] = coef[:, 5, 2]
    return out


def report():
    data = io.load(parent.DEST, PINS[7012])
    stripped = np.char.replace(data["prompt"], ". State: pending", "")
    np.testing.assert_array_equal(stripped, data["route"])
    data.update(coef=short_coefficients(data["coef"]), prompt=data["route"].copy())
    return {
        "run": 7030,
        "registration": REG,
        "sources": [PINS[n] for n in (7012, 7027, 7028)],
        "layout": "R7012 with the route text as prompt. Write at each description end and the request end. Coefficients for shared and blank reads now use the same frozen R7009 short-selector slopes. Same sign weights, two display orders and receipt states.",
    }, data


if __name__ == "__main__":
    io.save(DEST, *report())
