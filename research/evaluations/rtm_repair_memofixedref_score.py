"""R7781. Distinguish joint success from two wrong individual decisions."""

import numpy as np
import rtm_repair_memofixedref_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "09dd4f0751106d46b0ae9e2e1369de62e00a88e4eaae7670e1d811a70a379547"
COMMIT = "f41f8d758df37917770a49dedde4de025f25c13d"
DEST = src.file(7781, "score")


def labels():
    return 1 - 2 * (p.base.WORLDS[:, None, :] ^ p.base.ROWS[None, :, 2:4])


def evaluate(z, ref):
    v = z["vote"]
    if v.shape != (2, 4, 1024, 2, 8) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Incorrect individual choices")
    np.testing.assert_array_equal(v[..., 7], 0)
    q = (1 + v * labels()[None, ..., None]) / 2
    both = q.prod(3)
    wrong = (1 - q).prod(3)
    y = np.stack([q.mean(3), both, wrong, both + wrong], -1).reshape(
        2, 4, 16, 4, 2, 8, 8, 4
    )
    groups = y.mean((1, 3, 4, 5))
    overall = groups.mean(1)
    language = y.mean((1, 2, 3, 5))
    domain = groups.reshape(2, 2, 8, 8, 4).mean(2)
    product = v.prod(3) * (1 - 2 * p.base.ROWS[:, 4, None])
    agreement = (product == ref["vote"][..., :1]).mean((1, 2))
    tied = (v == 0).mean((1, 2, 3))
    diff = groups[..., :1, 0] - groups[..., 1:2, 0]
    rival = groups[..., :1, 0] - groups[..., [2, 4, 6], 0]
    a, b = adjusted(diff)[:, 0], adjusted(rival)
    keep = (
        (diff.mean(1)[:, 0] >= 0.02)
        & (language[:, :, 0, 0] > language[:, :, 1, 0]).all(1)
        & ((domain[:, :, 0, 0] - domain[:, :, 1, 0]) >= -0.01).all(1)
        & (overall[:, 0, 1] - overall[:, 1, 1] >= 0.01)
        & (a <= 0.05)
    )
    superior = keep & (rival.mean(1) >= 0.01).all(1) & (b <= 0.05).all(1)
    np.testing.assert_array_equal(
        overall[:, :, 0], 0.5 + 0.5 * (overall[:, :, 1] - overall[:, :, 2])
    )
    return {
        "groups": groups,
        "overall": overall,
        "language": language,
        "domain": domain,
        "agreement": agreement,
        "tied": tied,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def report():
    if LOCK != PINS[7780]:
        raise ValueError("Changed sides")
    return {
        "run": 7781,
        "registration": src.REG,
        "sources": [PINS[7774], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Backbone, family, reader, metrics (side average, both right, both wrong, parity accuracy). Independent tie splitting. Compare each signed product to original R7774 column zero.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(p.base.file(7774, "policy"), PINS[7774]))


if __name__ == "__main__":
    io.save(DEST, *report())
