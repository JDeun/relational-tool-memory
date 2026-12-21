"""R6443. How accurate must a question-only router be?"""

import numpy as np
import rtm_repair_factor_select as select
import rtm_repair_source_bound as bound

src = bound.src
PINS = bound.PINS
io = bound.io
DEST = src.file(6443, "route")


def route(votes, target, edge):
    # Selecting the wrong independent source yields zero expected edge.
    accuracy = ((1 + votes * target) / 2).mean(-1)
    return accuracy, 0.61375 + 0.21375 * accuracy[..., None] * edge


def report():
    p = io.load(select.score.priority.policy.DEST, PINS[6433])
    y = io.load(select.score.priority.DEST, PINS[6434])
    held = io.load(select.DEST, PINS[6439])
    b = io.load(bound.DEST, PINS[6442])
    votes = held["votes"][:, :, 1:]
    text = np.broadcast_to(np.sign(p["text"])[:, None], (*votes.shape[:3], 5, 48))
    readers = np.concatenate([votes, text], axis=3)
    edge = b["edge"][:, 4]
    acc, value = route(readers, 1.0 - 2 * y["topic"], edge)
    return {
        "run": 6443,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6433, 6434, 6439, 6442)],
        "heads": (*select.CONTROLS, *select.score.priority.policy.HEADS[2:7]),
        "layout": "Model, seed, explicit or centered, reader, population group. Required accuracy is for equality with the optimal shared sign. Readers choose one source then apply its frozen direction.",
    }, {
        "focus": acc,
        "rate": value,
        "required": b["edge"][:, 2] / edge,
        "beat": value > b["rate"][:, 2] + 1e-12,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
