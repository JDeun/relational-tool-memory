"""R8038. Freeze outputs only after matching the entire receipt prefix."""

import numpy as np
import rtm_repair_memolaneblank_data as p
from rtm_repair_memolane_policy import validate

io, PINS = p.io, p.PINS
DEST = p.file(8038, "policy")


def compare(old, new):
    for k in ("position", "symbols", "block"):
        np.testing.assert_array_equal(old[k], new[k])
    for i, t in np.ndindex(32, 2):
        k = old["position"][i, t] + 2
        np.testing.assert_array_equal(
            old["tokens"][i, t, :, :k], new["tokens"][i, t, :, :k]
        )
    np.testing.assert_allclose(old["movement"], new["movement"], atol=1e-4, rtol=1e-5)


def report():
    d = io.load(p.DEST, PINS[8035])
    rows = []
    for j, name in enumerate(p.MODELS):
        old = io.load(p.source.file(8024 + j, name), PINS[8024 + j])
        new = io.load(p.file(8036 + j, name), PINS[8036 + j])
        compare(old, new)
        rows.append(validate(new, d["fresh"]))
    return {
        "run": 8038,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8024, 8025, 8035, 8036, 8037)],
        "layout": "R8026 outputs, unchanged intervention and paired receipt inputs. Variable example length allowed only after the receipt.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
