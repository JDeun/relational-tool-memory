"""R7006. Freeze decisions for externally specified common reversal rates."""

import numpy as np
import rtm_repair_transferpanel_policy as prior

io, PINS = prior.io, prior.PINS
src = prior.src
REG = "3b5f5e56d6747789450203206a27369b87e69525"
READERS = (1, 15, 4, 5, 6, 10, 11)
METHODS = tuple(src.METHODS[i] for i in READERS)
RULES = ("calibrated", "naive", "neutral")
C = np.sort(np.r_[np.arange(11) / 20, 11 / 72, 13 / 36])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-commonflip-{label}.json"


DEST = file(7006, "policy")


def beliefs(c):
    if c.ndim != 1 or not np.isfinite(c).all() or (c < 0).any() or (c > 0.5).any():
        raise ValueError("Expected episode reversal probability in [0, 0.5]")
    strength = np.column_stack([1 - 2 * c, np.ones_like(c), np.zeros_like(c)])
    return (strength[..., None] * np.array([-0.9, 0.0, 0.9])).round(14)


def ideal(grid):
    u, z, d, role = 2 * np.indices((2, 2, 2, 2)) - 1
    bits = np.stack([u, u * z], axis=-1)
    scores = prior.base.old.judge(bits, role, d, grid[:, None, None, None, None])
    return prior.base.read.vote(scores)


def report():
    h = beliefs(C)
    grid = np.unique(h)
    panel = io.load(src.DEST, PINS[7000])
    choice = []
    for j, name in enumerate(src.MODELS):
        run = io.load(src.file(7001 + j, name), PINS[7001 + j])
        votes = prior.predict(run, panel["route"], grid, panel["weights"][j])[0]
        choice.append(votes[list(READERS)])
    return {
        "run": 7006,
        "registration": REG,
        "sources": [PINS[n] for n in (7000, 7001, 7002)],
        "methods": METHODS,
        "rules": RULES,
        "layout": "C indexes probability of an extra episode-wide label flip. H by c, rule and first nonzero fresh label (-,silent,+). Choices as R7003 with reduced method set. Oracle uses exact transmitted signs and signed tool role in order h,u,z,d,role.",
    }, {"c": C, "h": h, "grid": grid, "choice": np.stack(choice), "oracle": ideal(grid)}


if __name__ == "__main__":
    io.save(DEST, *report())
