"""R8242. Bind both placements and direct reads of the same candidate scores."""

import numpy as np
import rtm_repair_memoplaceone_data as p
from rtm_repair_memomentor_policy import ARMS, decode
from rtm_repair_memoruleview_read import read

io, PINS = p.io, p.PINS
DEST = p.file(8242, "policy")


def validate(v, x, prior):
    row = decode(v, x, prior, single=True)
    n = x["slot_query.weight"].shape[1]
    for key, size in [("trainQuery", 1024), ("testQuery", 1024), ("generalQuery", 120)]:
        if x[key].shape != (size, n) or not np.isfinite(x[key]).all():
            raise ValueError("Invalid observed queries")
    # Rebuild both placements' logits over candidates from a single unedited query.
    q = x["testQuery"].astype(float)
    unit = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    for arm, name in [(0, "slot"), (2, "external")]:
        text = unit @ x[name + "_query.weight"].astype(float).T
        peak = x["x"][128:, :, 5:13].reshape(1024, 8).astype(float)
        change = x["x"][128:, :, 13:17].reshape(1024, 4, 1) * np.array([-1.0, 1.0])
        for bit in (0, 1):
            expected = (
                text
                + 32 * float(x[name + "_sharp"]) * peak
                + 6
                * float(x[name + "_trust"])
                * (2 * bit - 1)
                * change.reshape(1024, 8)
            )
            np.testing.assert_allclose(
                x["scores"][:, bit, arm], expected, atol=5e-5, rtol=0
            )
    return row


def report():
    d = io.load(p.DEST, PINS[8239])
    pairs = [
        validate(
            d,
            io.load(p.file(n, name), PINS[n]),
            io.load(p.previous.file(n - 9, name), PINS[n - 9]),
        )
        for n, name in enumerate(p.MODELS, 8240)
    ]
    h = {k: np.stack([r[k] for r in pairs]) for k in pairs[0]}
    h["direct"] = read(h["scores"], h["states"])
    return {
        "run": 8242,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8231, 8232, 8239, 8240, 8241)],
        "arms": ARMS,
        "layout": "Shared pre-edit query at both placements, paired prior and off reuse checked, both replies and candidate reads before selection.",
    }, h


if __name__ == "__main__":
    io.save(DEST, *report())
