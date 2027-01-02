"""R8341. Unmask only if the allowed rule loses by more than 0.20."""

import numpy as np
import rtm_repair_memotwintext_policy as text
from rtm_repair_memopair_support import table

h, io, PINS, REG = text.h, text.io, text.PINS, text.REG


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwinignore-{label}.json"


DEST = file(8341, "policy")


def decide(x, gate):
    z = x["testScores"][:, None, None]
    agrees = table()[:, gate["treechoice"]].T[:, None, :] == np.arange(2)[None, :, None]
    valid = gate["treesupport"]
    support = np.stack((valid, ~valid), axis=1)
    permit = support[:, :, None] & agrees[:, None]
    keep = np.where(permit[:, :, :, None], z, -np.inf)
    free = np.where(agrees[:, None, :, None], z, -np.inf)
    delta = free.max(-1) - keep.max(-1)
    release = delta > 0.2
    rule = np.where(release, free.argmax(-1), keep.argmax(-1))
    direct = table()[rule, gate["states"][:, None, None, :]].astype(bool)
    out = x["testLogits"].argmax(-1).astype(bool).transpose(0, 2, 1)
    masked = np.stack([out[:, :2], out[:, 8:10]], axis=1)
    plain = np.repeat(out[:, None, 6:8], 2, axis=1)
    selected = np.where(release, plain, masked)
    return {
        "gap": delta,
        "release": release,
        "rule": rule,
        "actions": np.stack([selected, masked, plain, direct], axis=-1),
    }


def report():
    gate = io.load(h.DEST, PINS[8335])
    rows = [decide(h.raw(j)[0], gate) for j in range(2)]
    return {
        "run": 8341,
        "registration": REG,
        "sources": [PINS[n] for n in (8333, 8334, 8335)],
        "layout": "Retain or remove the old candidate mask using the same prompt and reply. Decisions from recorded model branches, no second confirmation.",
    }, h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())
