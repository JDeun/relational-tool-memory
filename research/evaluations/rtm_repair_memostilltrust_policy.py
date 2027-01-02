"""R8356. Freeze finite evidence and alternatives under both history scenarios."""

import numpy as np
import rtm_repair_memostill_policy as h
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memopair_support import table

io, PINS, REG = h.io, h.PINS, h.p.REG
NAMES = (
    "finite",
    "alwaysKeep",
    "alwaysFree",
    "gap",
    "directHybrid",
    "directHidden",
    "directChar",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostilltrust-{label}.json"


DEST = file(8356, "policy")


def decide(gate, j):
    """Use the same first question for valid and reversed history."""
    rules = table()
    bit = np.arange(2)
    agrees = rules[:, gate["choice"]].T[:, None] == bit[None, :, None]
    inside = agrees & gate["support"][:, None]
    np.testing.assert_array_equal(inside, gate["one"])
    allowed = np.stack((inside, agrees & ~gate["support"][:, None]), axis=1)
    np.testing.assert_array_equal(allowed.sum(-1), 2)

    # Request, history, possible reply, reader, rule. Only the history
    # contribution changes as the scenario is reversed.
    scores = gate["scores"][j, :, None, None]
    weighted = 8 * scores + np.log(9.0) * allowed[..., None, :]
    finite = np.where(agrees[:, None, :, None], weighted, -np.inf).argmax(-1)
    hybrid = scores[..., 0, :]
    kept = np.where(allowed, hybrid, -np.inf)
    free = np.where(agrees[:, None], hybrid, -np.inf)
    keep = kept.argmax(-1)
    plain = np.broadcast_to(free.argmax(-1), keep.shape)
    gap = free.max(-1) - kept.max(-1)
    live = np.stack((finite[..., 0], keep, plain, np.where(gap > 0.2, plain, keep)), -1)

    # Recover the recorded model action for each chosen hybrid rule. The
    # three direct readers apply their own finite-evidence choices instead.
    match = live[..., None] == gate["slot"][j, :, None, :, None, :]
    np.testing.assert_array_equal(match.sum(-1), 1)
    rows = np.arange(256)[:, None, None, None]
    actual = gate["writes"][j, rows, bit[None, None, :, None], match.argmax(-1)]
    direct = rules[finite[..., None], gate["states"][:, None, None, None, :]].astype(
        bool
    )
    return {
        "rule": np.concatenate((live, finite), axis=-1),
        "actions": np.concatenate((actual, direct), axis=-2).swapaxes(-1, -2),
    }


def report():
    gate = io.load(h.DEST, PINS[8353])
    return {
        "run": 8356,
        "registration": REG,
        "sources": [PINS[8353]],
        "arms": NAMES,
        "layout": "Model, request, valid or reversed history, reply, displayed state for actions, method. Freeze both branches before selecting a reply.",
    }, stack([decide(gate, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())
