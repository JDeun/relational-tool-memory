"""R8395. Freeze every delivery decision with and without the archive guard."""

import numpy as np
import rtm_repair_memodayhold_data as data
from rtm_repair_memodaypair_plan import plan

ARMS = ("internal", "external", "direct", "oracle", "oldCopy")


def _guard(choices, h, first, second):
    """Only one pair of replies per history can match both archived days."""
    rows = np.arange(len(h))
    r = h[rows, first]
    s = h[rows, second[rows, r]]
    index = 4 * r + s
    guarded = choices[:, :, 5:].copy()
    previous = choices[:, rows, 1 + r]
    preserve = previous == h[None, :, 4:, None]
    guarded[:, rows, index] = np.where(preserve, previous, guarded[:, rows, index])
    return guarded


def freeze(a, h, logits):
    """Select the first maximum day, then apply the same guard to all readers."""
    n = len(h)
    if not n or len(logits) != 2:
        raise ValueError("Expected a nonempty panel and both frozen models")
    tree = plan(a, h)
    first, second = tree["first"], tree["second"]
    choices = np.empty((2, n, 21, 4, 5), dtype=np.uint8)
    for model, raw in enumerate(logits):
        if (
            raw.shape != (n, 21, 4, 3, 4)
            or raw.dtype.kind != "f"
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected finite four-day logits for all three readers")
        choices[model, ..., :3] = raw.argmax(-1)
    choices[..., 3] = tree["oracle"].argmax(-1)
    choices[..., 4] = h[:, None, 4:]
    return {
        "choices": choices,
        "guarded": _guard(choices, h, first, second),
        "mass": tree["mass"],
        "first": first,
        "second": second,
    }


def report():
    public = data.read(8392)
    if len(public["a"]) != 4096:
        raise ValueError("R8392 requires 4096 fresh histories")
    logits = [data.read(n)["logits"] for n in (8393, 8394)]
    frozen = freeze(public["a"], public["h"], logits)
    for key in ("first", "second"):
        np.testing.assert_array_equal(frozen[key], public[key])
    return {
        "run": 8395,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8392, 8393, 8394)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": (
            "Model, history, branch, target SKU 4 through 7, reader. Choices "
            "use branch 0 before receipts, 1+r after one, 5+4*r+s after two. "
            "Guarded decisions use branch 4*r+s. Day codes are zero-based."
        ),
        "guard": (
            "When both replies match their archived days, preserve each "
            "reader's first prediction if it matches the target's archived day. "
            "Otherwise use its two-receipt prediction."
        ),
    }, frozen


if __name__ == "__main__":
    data.io.save(data.file(8395, "policy"), *report())
