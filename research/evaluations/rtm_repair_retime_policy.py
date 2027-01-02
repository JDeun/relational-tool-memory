"""R6697. Fix trust transfer and verify identical empty-history controls."""

import json

import numpy as np
import rtm_repair_crossbody_policy as cross
import rtm_repair_retime_stream as src

io = src.io
PINS = src.PINS
DEST = src.file(6697, "policy")
GATES = (0, 2)


def inspect(margins, old):
    if margins.shape != (2, 2, 7, 4, 2, 48, 4, 2, 32) or not np.isfinite(margins).all():
        raise ValueError("Invalid predictions")
    for h in (0, 6):
        native = old[:, h, 14:, ..., 0, 0, 0]
        expected = np.broadcast_to(
            native[:, None, ..., None, None, None], margins[:, :, h].shape
        )
        np.testing.assert_allclose(margins[:, :, h], expected, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(margins[:, 0, h], margins[:, 1, h])
    return np.sign(margins).astype(np.int8)


def report():
    frozen = io.load(cross.DEST, PINS[6677])
    used = frozen["active"][:, list(GATES), 14:]
    if used.shape != (2, 2, 4, 2, 48) or not used[:, 1].all():
        raise ValueError("Gate shift")
    rows = []
    for j, name in enumerate(cross.data.NAMES):
        old = io.load(cross.data.file(6675 + j, "apply-" + name), PINS[6675 + j])
        path = src.file(6695 + j, name)
        v = io.load(path, PINS[6695 + j])
        meta = json.loads(path.read_text())
        if (
            meta["registration"] != src.REG
            or meta["heads"] != list(cross.HEADS)
            or meta["sources"]
            != [PINS[n] for n in (6645 + j, 6672, 6673 + j, 6675 + j, 6694)]
        ):
            raise ValueError("Changed dependencies")
        live = v["live"]
        if (
            live.shape != (4, 2)
            or not (live[:, 0] == 24).all()
            or live[:, 1].max() > 1.0e-3
        ):
            raise ValueError("Live replay failed")
        rows.append(inspect(v["margin"], old["margin"]))
    return {
        "run": 6697,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6675, 6676, 6677, 6694, 6695, 6696)],
        "gates": ["history", "on"],
        "heads": cross.HEADS,
        "layout": "Frozen signed choices by model, seed, trust, reader, style, role, ticket, condition, population and path. Apply the original history decision or always enable, with identical decisions for every reader.",
    }, {"active": used, "choice": np.stack(rows)}


if __name__ == "__main__":
    io.save(DEST, *report())
