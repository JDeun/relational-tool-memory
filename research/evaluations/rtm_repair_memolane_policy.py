"""R8026. Freeze all continuations and audit the pair design before execution scoring."""

import numpy as np
import rtm_repair_memolane_data as p

io, PINS = p.io, p.PINS
DEST = p.file(8026, "policy")
FIELDS = (
    "suffix",
    "generated",
    "first",
    "length",
    "contrast",
    "restore",
    "movement",
    "position",
    "block",
    "secondsByTask",
)


def validate(x, fresh):
    t = x["tokens"]
    if (
        t.ndim != 4
        or t.shape[:3] != (32, 2, 2)
        or x["generated"].shape != (32, 2, 3, 20)
    ):
        raise ValueError("Bad archive dimensions")
    symbols = x["symbols"]
    if symbols.shape != (3,) or len(set(symbols)) != 3:
        raise ValueError("Ambiguous symbol IDs")
    np.testing.assert_array_equal(t[::2, :, 0], t[1::2, :, 0])
    for i, j in np.ndindex(32, 2):
        k = x["position"][i, j]
        blank, text = t[i, j]
        np.testing.assert_array_equal(np.flatnonzero(blank != text), [k])
        if (
            not 0 < k < len(text) - 1
            or text[k + 1] < 0
            or blank[k] != symbols[2]
            or text[k] != symbols[int(fresh[i])]
        ):
            raise ValueError("Wrong receipt")
        if (np.diff((blank >= 0).astype(int)) > 0).any():
            raise ValueError("Unexpected padding")
    n = x["length"]
    if n.shape != (32, 2, 3) or (n < 1).any() or (n > 20).any():
        raise ValueError("Unexpected generation length")
    np.testing.assert_array_equal(x["generated"] >= 0, np.arange(20) < n[..., None])
    np.testing.assert_array_equal(x["first"], x["generated"][..., 0])
    for k in ("generated", "suffix", "length"):
        np.testing.assert_array_equal(x[k][::2, :, 0], x[k][1::2, :, 0])
    if (x["restore"] > 0.003).any() or (x["contrast"][..., 0] > 0.003).any():
        raise ValueError("Failed self or paired control")
    return {k: x[k] for k in FIELDS}


def report():
    d = io.load(p.DEST, PINS[8023])
    rows = [
        validate(io.load(p.file(n, name), PINS[n]), d["fresh"])
        for n, name in enumerate(p.MODELS, 8024)
    ]
    return {
        "run": 8026,
        "registration": p.REG,
        "sources": [PINS[i] for i in range(8023, 8026)],
        "arms": p.ARMS,
        "layout": "Model, case, task and arm. Contrast has one row per pair. No generated call is repaired, passed to a policy or graded in this step.",
    }, {k: np.stack([r[k] for r in rows]) for k in FIELDS}


if __name__ == "__main__":
    io.save(DEST, *report())
