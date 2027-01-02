"""R7486. Attribute prewrite disagreement and test the preregistered subtraction."""

import numpy as np
import rtm_repair_memodelta_policy as p
from rtm_repair_memobind_score import exact, holm

io, PINS = p.io, p.PINS
LOCK = "a68821157dbeef14fe278d0e8881ef33b9f7a4b0deb2d04e2f8fcd4dd1cda60c"
COMMIT = "7a69482ca1ae3fbceeaa8c4702f34e3651f66bb0"
DEST = p.file(7486, "score")


def evaluate(z):
    x, v = z["paths"], z["votes"]
    if not np.array_equal(p.METHODS, z["methods"]) or any(
        a.shape != (2, 32, 2, 2, 2, 2, 2, 9)
        or not np.isin(a, [-1, 0, 1]).all()
        or a.dtype.kind != "i"
        for a in (x, v)
    ):
        raise ValueError("Unrecognized readout")
    mapped, asked, slip, world = np.indices((2, 2, 2, 2))
    label = 1 - 2 * np.where(mapped == asked, world, slip)
    points = 1 + v * label[..., None]
    accuracy = points.mean((1, 2, 3, 4, 5, 6)) / 2
    lang = points.mean((1, 3, 4, 5, 6)) / 2
    totals = points.sum((2, 3, 4, 5, 6))
    diff = (totals[..., :1] - totals[..., 1:5]).reshape(2, 2, 16, 4).sum(1)
    adjusted = holm(np.apply_along_axis(exact, 1, diff) / 65536.0)
    passed = (
        (adjusted <= 0.05)
        & (diff.sum(1) / 2048 >= 0.02)
        & (lang[..., :1] > lang[..., 1:5]).all(1)
    )
    # Only cases that really ask for the function, before any routing mistakes.
    y = x.reshape(2, 32, 2, 4, 2, 2, 9)[:, :, :, [0, 3]]
    scores = (1 + y * np.array([1, -1])[:, None]).mean((1, 2, 3, 4, 5)) / 2
    delta, full, key = np.moveaxis(y[..., :3], -1, 0)
    change = delta != key
    miss = full != key

    def count(a):
        return a.reshape(2, -1).sum(1)

    categories = np.stack(
        [
            count(~change & ~miss),
            count(~change & miss),
            count(change & miss),
            count(change & ~miss),
        ],
        axis=1,
    )
    if not (categories.sum(1) == 512).all():
        raise ValueError("Lost requests")
    agreement = 1 - count(change) / 512
    prediction = (
        (agreement >= 0.95)
        & (scores[:, 0] - scores[:, 1] >= 0.03)
        & (scores[:, 0] - scores[:, 2] < 0.02)
    )
    return {
        "accuracy": accuracy,
        "functionOnly": scores,
        "agreement": agreement,
        "language": lang,
        "paired": diff,
        "adjusted": adjusted,
        "categories": categories,
        "predicted": prediction,
        "comparison": passed,
        "valid": passed.all(1),
    }


def report():
    if LOCK != PINS[7485]:
        raise ValueError("Unfrozen decisions")
    return {
        "run": 7486,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "On true function requests only, counts in order neither residual nor final answer changes from prewrite, final only, both, residual only. Paired comparisons use both sources and frozen gate.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
