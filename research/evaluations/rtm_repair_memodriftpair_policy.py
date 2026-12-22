"""R8107. Compare memory-only, text-only and direct use of two service audits."""

import numpy as np
import rtm_repair_memodriftpair_data as p
from rtm_repair_memodriftpair_decide import decide
from rtm_repair_memotopic_direct import NAMES

io, PINS = p.io, p.PINS
DEST = p.file(8107, "policy")
ARMS = (
    "slotDiff",
    "offDiff",
    "externalDiff",
    "noIndividualsDiff",
    "slot",
    "off",
    "external",
    "noJoint",
    "forcedOpposite",
    *NAMES[:6],
    "scaledMean",
    "ridge",
    "slotRule",
    "externalRule",
)


def validate(x, old, keys):
    np.testing.assert_array_equal(x["keys"], keys)
    np.testing.assert_array_equal(
        x["weights"], np.stack([old["slot_router"], old["external_router"]])
    )
    np.testing.assert_array_equal(x["sim"][:256], old["sim"][:256])
    np.testing.assert_array_equal(x["scale"], old["scale"])
    a = x["sim"][256:]
    np.testing.assert_array_equal(a[np.arange(512) ^ 2], a[:, ::-1])
    np.testing.assert_array_equal(a[np.arange(512) ^ 12], a)
    if (
        x["seconds"].shape != (10,)
        or not np.isfinite(x["seconds"]).all()
        or not (x["seconds"] >= 0).all()
    ):
        raise ValueError("Invalid capture timing")
    tokens = x["tokens"]
    if tokens.ndim != 3 or tokens.shape[:2] != (512, 3):
        raise ValueError("Missing token sequences")
    np.testing.assert_array_equal(
        x["writePositions"], np.arange(tokens.shape[-1] - 5, tokens.shape[-1] - 1)
    )
    positions = x["pastPos"]
    if (
        positions.shape != (512,)
        or positions.dtype.kind not in "iu"
        or (positions < 0).any()
        or (positions >= tokens.shape[-1] - 5).any()
    ):
        raise ValueError("Past receipt must precede all four memory slots")
    expected = x["bits"][keys[256:, 0].astype(int)]
    np.testing.assert_array_equal(
        tokens[np.arange(512), :, positions], np.repeat(expected[:, None], 3, axis=1)
    )


def report():
    d = io.load(p.DEST, PINS[8104])
    keys = p.public(d)["keys"]
    rows = []
    for i, name in enumerate(p.MODELS):
        old = io.load(p.first.file(8087 + i, name), PINS[8087 + i])
        x = io.load(p.file(8105 + i, name), PINS[8105 + i])
        validate(x, old, keys)
        rows.append(x)
    fields = {
        k: np.stack([x[k] for x in rows]) for k in ("logits", "sim", "scale", "weights")
    }
    return {
        "run": 8107,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8087, 8088, 8104, 8105, 8106)],
        "arms": ARMS,
        "layout": "Two models by 32 pairs, four change states, two queries, nineteen decisions. Each contrast uses two memory settings for exactly the same tokens. The off contrast uses corresponding dual-inverted text.",
    }, decide(**fields, keys=keys, train=d["train"])


if __name__ == "__main__":
    io.save(DEST, *report())
