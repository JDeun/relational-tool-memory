"""R7509. Freeze repeat-call choices using only the two observed records per tool."""

import numpy as np
import rtm_repair_memobranch_data as src
from rtm_repair_memobind_policy import choose
from rtm_repair_memoprior_policy import RATES

io, PINS = src.io, src.PINS
REG = "db281ecc12ae1d6869329b5abf2a00b036fb9ed4"
METHODS = (
    "own conflict",
    "random",
    "prefer agreement",
    "low similarity",
    "cosine conflict",
    "keep both",
    "ignore past",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoconflict-{label}.json"


DEST = file(7509, "policy")


def observed(paths, phi):
    if (
        paths.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or paths.dtype.kind != "i"
        or not np.isin(paths, (-1, 0, 1)).all()
        or phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
    ):
        raise ValueError("Unexpected observation table")
    # Keep the two assignments requesting the actual function and both slip values.
    acts = paths.reshape(2, 32, 2, 4, 2, 2, 16)[:, :, :, [0, 3]].reshape(
        2, 32, 8, 2, 16
    )
    v = np.empty((3, 32, 8, 2, 2, 3), np.int8)
    delta = phi[:, 2, 0] - phi[:, 2, 1]
    cos = (phi[:, :2] * delta[:, None, None, :]).sum(-1)
    for a, b in np.ndindex(2, 2):
        # A fixed observed record pair also occurs under the opposite truth.
        joint = acts[..., a, 0 if a == b else 13]
        alt = acts[..., 1 - a, 14 if a == b else 10]
        if not np.array_equal(joint, alt):
            raise ValueError("Same observations gave different answers across worlds")
        v[:2, ..., a, b, :] = np.stack([joint, acts[..., a, 15], acts[..., b, 11]], -1)
        past, probe = cos[:, 0, a], cos[:, 1, b]
        v[2, ..., a, b, :] = choose(np.stack([(past + probe) / 2, past, probe], -1))[
            :, None, :
        ]
    sim = np.round((phi[:, 0, :, None, :] * phi[:, 1, None, :, :]).sum(-1), 12)
    return v, sim


def choices(v, sim):
    if (
        v.shape != (3, 32, 8, 2, 2, 3)
        or sim.shape != (32, 2, 2)
        or not np.isfinite(sim).all()
    ):
        raise ValueError("Incomplete observations")
    conflicts = np.abs(v[..., 1] - v[..., 2]).reshape(3, 32, 8, 4)

    def pick(scores):
        diff = scores[:, :16, :, :, None] - scores[:, 16:, :, None, :]
        return 0.5 + 0.5 * np.sign(diff)

    own = pick(conflicts)
    similarity = pick(np.broadcast_to(-sim.reshape(1, 32, 1, 4), conflicts.shape))
    return np.stack(
        [
            own,
            np.full_like(own, 0.5),
            1 - own,
            similarity,
            np.broadcast_to(own[2], own.shape),
        ],
        -1,
    )


def policy(d, x, rerun):
    if not np.array_equal(rerun, d["runs"][:, 0]):
        raise ValueError("Past rerun mismatch")
    v, sim = observed(x["paths"], d["testPhi"])
    return {
        "votes": v,
        "similarity": sim,
        "pick": choices(v, sim),
        "rates": RATES,
        "methods": np.array(METHODS),
        "rerun": rerun,
    }


def report():
    from rtm_repair_memobranch_order import entries as order
    from rtm_repair_memobranch_other import entries as other

    # The evaluator replays both alternatives. A trial receives only one result.
    rerun = np.asarray([row[2] for row in order() + other()])
    d = io.load(src.DEST, PINS[7503])
    x = io.load(src.file(7506, "policy"), PINS[7506])
    return {
        "run": 7509,
        "registration": REG,
        "sources": [PINS[7503], PINS[7506]],
        "layout": "Observed past and check rule indices. Probability of verifying the first of two tasks, no truth input. Order and control tasks paired by instruction.",
    }, policy(d, x, rerun)


if __name__ == "__main__":
    io.save(DEST, *report())
