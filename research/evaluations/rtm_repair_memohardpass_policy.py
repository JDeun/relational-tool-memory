"""R8263. Freeze one-hot writes and the exact rule interpretation of the same choices."""

import numpy as np
import rtm_repair_memodiscount_data as p
import rtm_repair_memostaleone_policy as stale
from rtm_repair_memodispute_direct import NAMES

io, PINS = p.io, p.PINS
REG = "2a5cf414f36cbf93c052c3ab02bce6ad1cc024c4"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memohardpass-{label}.json"


DEST = file(8263, "policy")


def conditions(h, s):
    clean = h["actions"]
    changed = s["actions"]
    old = np.concatenate(
        (
            h["extra"][..., 3:4],
            clean[..., [0, 4]],
            h["topRule"][..., 12:13],
            clean[..., 9:],
        ),
        -1,
    )
    flipped = np.concatenate(
        (
            h["extra"][..., 4:5],
            changed[..., [0, 3]],
            h["topRule"][..., 13:14],
            changed[..., 6:],
        ),
        -1,
    )
    return np.stack((old, flipped))


def report():
    h = io.load(p.file(8257, "policy"), PINS[8257])
    s = io.load(stale.DEST, PINS[8260])
    return {
        "run": 8263,
        "registration": REG,
        "sources": [PINS[8257], PINS[8260]],
        "arms": ("forced", "adaptive", "noQuery", "sameRule", *NAMES),
        "layout": "Clean or nearest record inverted, model, request, observed bit, state, reader. Use only reply-compatible peaks.",
    }, {"actions": conditions(h, s)}


if __name__ == "__main__":
    io.save(DEST, *report())
