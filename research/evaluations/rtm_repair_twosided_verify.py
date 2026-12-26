"""R7281. Independently verify action and comparator certificates."""

import numpy as np
import rtm_repair_twosided_score as s
from rtm_repair_reproduce import compare
from rtm_repair_twosided_check import certificate

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7281, "verify")


def verify(table, old):
    lo = np.maximum(0, np.minimum.reduce(table[:, :, :, 0], axis=2))
    one = np.minimum.reduce(table[:, :, :, 1], axis=2)
    hi = np.minimum(one, table[:, :, :, 2].sum(2))
    if (
        np.any(lo > hi + 1e-12)
        or np.any(lo[0] > hi[1] + 1e-12)
        or not np.allclose(one[1], old, atol=1e-12, rtol=0)
    ):
        raise ValueError("Contradiction with inclusion or previous bounds")
    return {
        "certificate": table,
        "lower": lo,
        "upper": hi,
        "tight": hi - lo <= 0.0005 + 1e-12,
        "excluded": hi < 0.01 - 1e-12,
        "possible": lo >= 0.01 - 1e-12,
    }


def report():
    index, f, mass, _, x = s.inputs()
    cert = np.stack(
        [
            np.stack(
                [
                    certificate(
                        index,
                        f["state"],
                        raw,
                        mass,
                        x[k][j],
                        x[k + "Mix"][j],
                        k == "slot",
                    )
                    for j, raw in enumerate(f["raw"])
                ]
            )
            for k in ("slot", "query")
        ]
    )
    old = io.load(p.source.DEST, PINS[7277])["upper"]
    expected = verify(cert, old)
    compare(io.load(s.DEST, PINS[7280]), expected)
    return {
        "run": 7281,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7277, 7279, 7280)],
        "layout": "Independent finite sums and policy-class inclusion. The separate query bound must equal R7277.",
    }, {k: v for k, v in expected.items() if k != "certificate"}


if __name__ == "__main__":
    io.save(DEST, *report())
