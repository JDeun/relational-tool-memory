"""R6925. Intervention receipts from all ordered tool pairs, not model inputs."""

import numpy as np
import rtm_repair_echo_tools as tools
import rtm_repair_slotrepeat_data as previous

io, PINS = previous.io, previous.PINS
REG = "6894d5f324600c308b8d48a6aafb45f0b8d83288"
SIGNS = previous.SIGNS
ACTIONS = (
    "skip",
    "repeat",
    "flip_agree",
    "flip_conflict",
    "agree_A",
    "agree_B",
    "conflict_A",
    "conflict_B",
    "current_A",
    "current_B",
)
DRIFT = (0.0, 0.25, 0.5, 1.0)
HORIZON = (1, 8)
FEE = 0.05


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-echo-{label}.json"


DEST = file(6925, "data")


def decode(x, stored):
    # Identify the sign actually returned by the B call after each edit.
    # Prohibit learning from the leak flag or from unobserved alternatives.
    a, b = x["pairs"].T
    if len(set(zip(a, b, strict=True))) != 56 or (a == b).any():
        raise ValueError("Missing tool pairs")
    table = stored["outputs"][x["pairs"]].transpose(0, 2, 1, 3)
    np.testing.assert_array_equal(x["isolated"], table)
    np.testing.assert_array_equal(
        x["inputs"], stored["inputs"][x["pairs"]].transpose(0, 2, 1)
    )
    y = x["observed"]
    eq = y[..., None] == table[:, :, 1, None, None, :]
    valid = x["changed"] >= 0
    if not (eq.sum(-1)[valid] == 1).all() or eq[~valid].any():
        raise ValueError("Non-identifying response")
    state = eq[..., 1].astype(np.int8) - eq[..., 0].astype(np.int8)
    np.testing.assert_array_equal(state[..., 0], state[..., 1])
    np.testing.assert_array_equal(state[..., 0], state[..., 3])
    np.testing.assert_array_equal(state, np.broadcast_to(state[:1], state.shape))
    np.testing.assert_array_equal(state[0, :, :, 2], [[1, -1], [-1, 0], [-1, 0]])
    return state[0]


def report():
    stored = io.load(previous.DEST, PINS[6919])
    x = tools.fixtures()
    key = decode(x, stored)
    return {
        "run": 6925,
        "registration": REG,
        "sources": [PINS[6919]],
        "actions": ACTIONS,
        "drift": DRIFT,
        "horizon": HORIZON,
        "fee": FEE,
        "layout": "56 ordered pairs. Three stages: archived agreement, archived disagreement, current disagreement. Observed traces show original, repeated, cache negated and restored. Audit-only tables cover every feasible case. State zero means impossible leakage.",
    }, {**x, "state": key}


if __name__ == "__main__":
    io.save(DEST, *report())
