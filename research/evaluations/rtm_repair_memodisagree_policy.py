"""R7638. Route to the previously measured decoder only on disagreement or ties."""

import numpy as np
import rtm_repair_memojoin_data as src
import rtm_repair_memojoin_policy as base

io, PINS = src.io, src.PINS
REG = "906bea0e673d3d73e90c37f2892aadb61a7439e7"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodisagree-{label}.json"


DEST = file(7638, "policy")


def view(phi):
    if phi.shape[:4] != (32, 2, 2, 2) or not np.isfinite(phi).all():
        raise ValueError("Missing tool features")
    gap = (phi[:, :, 0] * (phi[:, :, 1, 0] - phi[:, :, 1, 1])[:, :, None]).sum(-1)
    return base.choose(gap)


def policy(d, x):
    a, b = [view(d[k].astype(float)) for k in ("oldPhi", "testPhi")]
    agreement = a * b == 1
    opposite = a * b == -1

    def joint(condition):
        return (condition[:, 0, :, None] & condition[:, 1, None, :]).reshape(32, 4)

    route = ~joint(agreement)
    double = joint(opposite)
    same = (a[:, 0, :, None] * a[:, 1, None, :]).reshape(32, 4)
    if (same[~route] == 0).any() or (double & ~route).any():
        raise ArithmeticError("Inconsistent routing")
    # These depend on displayed query order and observed calls only.
    rows = src.ROWS[::2]
    order = (1 - 2 * (rows[:, 2] ^ rows[:, 3])).reshape(32, 8)
    signed = same[:, None, :] * order[:, :, None]
    v = x["vote"]
    if v.shape != (2, 32, 8, 4, 14) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Invalid previous votes")
    fallback = np.where(
        route[None, :, None, :, None], v[..., [0, 3, 2, 1]], signed[None, ..., None]
    )
    choose = np.concatenate(
        [fallback[..., :1], v[..., [5, 4, 0]], fallback[..., 1:]], -1
    )
    return {
        "vote": choose.astype(np.int8),
        "route": route,
        "double": double,
        "views": np.stack([a, b]),
    }


def report():
    return {
        "run": 7638,
        "registration": REG,
        "sources": [PINS[7623], PINS[7626]],
        "layout": "True routes away from direct agreement. Seven choices before the cost-matched randomized comparison. Two independent views for every individual observation.",
    }, policy(io.load(src.DEST, PINS[7623]), io.load(base.DEST, PINS[7626]))


if __name__ == "__main__":
    io.save(DEST, *report())
