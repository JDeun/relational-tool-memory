"""R6089. Cross initial decision with inspection selection after memory corruption."""

import numpy as np
import rtm_repair_plan as old

data = old.data
io = data.io
PINS = old.PINS
REG = "ae13baaae213da08c731771cdfa24d33a3fe147b"
DEST = data.file(6089, "conflict-plan")
READERS = ("joint", "off", "mean")
RULES = ("joint", "off", "mean", "conflict")


def select(inside, base):
    inside, base = np.broadcast_arrays(inside, base)
    if not np.isfinite(inside + base).all() or not np.all(
        (inside >= 0) & (inside <= 1) & (base >= 0) & (base <= 1)
    ):
        raise ValueError("Invalid forecasts")
    p = np.stack([inside, base, (inside + base) * 0.5], axis=2)
    different = (inside >= 0.5) != (base >= 0.5)
    combined = abs(inside - 0.5) + abs(base - 0.5)
    priority = np.where(different, combined, -1.0)
    priority = np.where(different.any(-1, keepdims=True), priority, -abs(inside - 0.5))
    rank = np.concatenate([-abs(p - 0.5), priority[:, :, None]], axis=2)
    buy = rank.argmax(-1, keepdims=True) == np.arange(4)
    return {"prob": p, "buy": buy, "different": different}


def report():
    v = io.load(old.DEST, PINS[6084])
    values = select(v["revision"], v["prob"][:, None, 3])
    for a in values.values():
        np.testing.assert_array_equal(a[:, 0], a[:, 2])
    np.testing.assert_array_equal(values["buy"][:, 0, 0], v["buy"][:, 0])
    np.testing.assert_array_equal(values["buy"][:, 0, 1], v["buy"][:, 3])
    return {
        "run": 6089,
        "registration": REG,
        "source": PINS[6084],
        "readers": READERS,
        "selectors": RULES,
        "layout": "Exploratory. Model, original/swapped/restored, reader or selector, pair, case.",
    }, values


if __name__ == "__main__":
    io.save(DEST, *report())
