"""R7545. Exchange only arrival time, keeping each input paired with its value."""

import numpy as np
import rtm_repair_memofeedback_data as src
import torch
from rtm_repair_memofeedback_layer import measure
from rtm_repair_memofeedback_policy import METHODS, STATES, choose

io, PINS = src.io, src.PINS
REG = "224d798f500538a271ed9385c1f3e98840b8b103"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotime-{label}.json"


DEST = file(7545, "policy")
ORDER = (
    "joint",
    "latest",
    "earlier",
    "prefer latest on disagreement",
    "latest minus earlier",
)
RATES = np.array([0.8, 0.5, 0.2])


def reversal(phi):
    if phi.ndim != 4 or phi.shape[:3] != (32, 3, 2) or not np.isfinite(phi).all():
        raise ValueError("Malformed observations")
    x = torch.as_tensor(phi, dtype=torch.float32)
    error = np.empty((32, 2, 2, 2, 2), np.float32)
    for a, b, flip in np.ndindex(2, 2, 2):
        left, right = x[:, 0, a], x[:, 1, b]
        q = x[:, 2, [flip, 1 - flip]]
        discrepancy = (measure(left, right, q) - measure(right, left, q)).abs()
        error[:, a, b, flip] = discrepancy.amax(2).numpy()
    if error.any():
        raise ValueError("Order-sensitive distance")
    return error


def actions(z):
    x = z["margin"]
    if (
        x.shape != (2, 32, 2, 2, 2, 2, 2, 7, 9)
        or not np.isfinite(x).all()
        or not np.array_equal(z["methods"], METHODS)
        or not np.array_equal(z["states"], STATES)
        or not np.array_equal(choose(x), z["paths"])
    ):
        raise ValueError("Mismatched votes")
    m = (
        x.reshape(2, 32, 2, 4, 2, 2, 7, 9)[:, :, :, [0, 3], :, :, :, :7]
        .reshape(2, 32, 8, 2, 7, 7)
        .transpose(0, 5, 1, 2, 3, 4)
    )
    # a identifies the rule supplying the first input. The second input
    # returns the opposite rule's output. Both truths give the same joint read.
    joint = choose(m[..., 4])
    if not np.array_equal(joint, choose(m[..., ::-1, 1])):
        raise ValueError("Truth leak")
    latest = np.stack([m[..., 6], m[..., ::-1, 2]], -1)
    early = latest[..., ::-1]
    label = choose(latest)
    agreed = np.where(label != choose(early), label, joint[..., None])
    return np.stack(
        [
            np.broadcast_to(joint[..., None], latest.shape),
            label,
            choose(early),
            agreed,
            choose(latest - early),
        ],
        -1,
    )


def report():
    d = io.load(src.DEST, PINS[7536])
    x = io.load(src.file(7539, "policy"), PINS[7539])
    return {
        "run": 7545,
        "registration": REG,
        "sources": [PINS[7536], PINS[7539]],
        "layout": "Reversal error by item, rule at first input, rule at second, display, channel. Choices by model, reader, item, language/mapping/receipt, first input rule, newest input index, decision.",
    }, {
        "error": reversal(d["testPhi"]),
        "choices": actions(x),
        "rates": RATES,
        "order": np.array(ORDER),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
