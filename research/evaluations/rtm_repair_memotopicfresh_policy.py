"""R8101. Freeze all quantity predictions and equal-budget verification choices."""

import numpy as np
import rtm_repair_memotopicfresh_data as p
from rtm_repair_memotopic_direct import NAMES
from rtm_repair_memotopicfresh_decide import decide

io, PINS = p.io, p.PINS
DEST = p.file(8101, "policy")
ARMS = (*p.ARMS, *NAMES[:6], "scaledMean", "ridge", "slotRule", "externalRule")


def validate(x, old, keys):
    np.testing.assert_array_equal(x["keys"], keys)
    np.testing.assert_array_equal(
        x["weights"], np.stack([old["slot_router"], old["external_router"]])
    )
    np.testing.assert_array_equal(x["sim"][:256], old["sim"][:256])
    np.testing.assert_array_equal(x["scale"], old["scale"])
    a = x["sim"][256:]
    np.testing.assert_array_equal(a[np.arange(128) ^ 2], a[:, ::-1])
    if (
        x["seconds"].shape != (7,)
        or not np.isfinite(x["seconds"]).all()
        or not (x["seconds"] >= 0).all()
    ):
        raise ValueError("Invalid capture timing")
    tokens = x["tokens"]
    if tokens.ndim != 3 or tokens.shape[:2] != (128, 3):
        raise ValueError("Missing token sequences")
    np.testing.assert_array_equal(
        x["writePositions"], np.arange(tokens.shape[-1] - 5, tokens.shape[-1] - 1)
    )
    positions = x["pastPos"]
    if (
        positions.shape != (128,)
        or positions.dtype.kind not in "iu"
        or (positions < 0).any()
        or (positions >= tokens.shape[-1] - 5).any()
    ):
        raise ValueError("Past receipt must precede all four memory slots")
    expected = x["bits"][keys[256:, 0].astype(int)]
    np.testing.assert_array_equal(
        tokens[np.arange(128), :, positions], np.repeat(expected[:, None], 3, axis=1)
    )


def report():
    d = io.load(p.DEST, PINS[8098])
    keys = p.public(d)["keys"]
    rows = []
    for i, name in enumerate(p.MODELS):
        old = io.load(p.first.file(8087 + i, name), PINS[8087 + i])
        x = io.load(p.file(8099 + i, name), PINS[8099 + i])
        validate(x, old, keys)
        rows.append(x)
    fields = {
        k: np.stack([x[k] for x in rows]) for k in ("logits", "sim", "scale", "weights")
    }
    return {
        "run": 8101,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8087, 8088, 8098, 8099, 8100)],
        "arms": ARMS,
        "layout": "Joint vs individual signed quantity margins, before seeing the southern target or the result of any recheck. Confidence ties use one common permutation.",
    }, decide(**fields, keys=keys, train=d["target"][:256])


if __name__ == "__main__":
    io.save(DEST, *report())
