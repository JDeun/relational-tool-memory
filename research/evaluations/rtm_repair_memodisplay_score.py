"""R7684. Exploratory per-display decisions on the frozen symmetry task set."""

import numpy as np
import rtm_repair_memodisplay_policy as p
from rtm_repair_memobind_score import holm

io, PINS, src = p.io, p.PINS, p.src
LOCK = "6e89a077b3f97704d7dec43e0efd8ceb3f287f31db11ac64d6abd5d8af9c7e43"
COMMIT = "2286c561ff98604af7d7af2d82717b928b2830ea"
DEST = p.file(7684, "score")


def target():
    swaps = np.bitwise_xor.reduce(src.ROWS[:, 2:], axis=1)
    world = src.WORLDS[:, 0] ^ src.WORLDS[:, 1]
    return 1 - 2 * (world[:, None] ^ swaps)


def evaluate(z, previous):
    vote = z["vote"]
    if vote.shape != (2, 4, 1024, 10) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid decisions")
    points = (1 + target()[None, :, :, None] * vote) / 2
    overall = points.mean((1, 2))
    np.testing.assert_array_equal(overall[:, [0, 4, 6]], previous["single"])
    np.testing.assert_array_equal(overall[:, 8], 0.5)
    groups = points.reshape(2, 4, 16, 4, 2, 8, 10).mean((1, 3, 4, 5))
    language = points.reshape(2, 4, 16, 4, 2, 8, 10).mean((1, 2, 3, 5))
    disagree = (vote[:, :, ::2] != -vote[:, :, 1::2]).mean((1, 2))
    diff = groups[..., 1:2] - groups[..., [0, 3]]
    flips = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    raw = (abs(flips @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    adjusted = holm(raw)
    passed = (
        (overall[:, 1] - overall[:, 0] >= 0.03)
        & (overall[:, 1] >= 0.55)
        & ((language[..., 1] - language[..., 0] >= 0.02).all(1))
        & (overall[:, 1] - overall[:, 3] >= 0.02)
        & (disagree[:, 1] <= 0.8 * disagree[:, 0])
        & (disagree[:, 0] > 0)
    )
    return {
        "overall": overall,
        "groups": groups,
        "language": language,
        "disagree": disagree,
        "gain": diff.mean(1),
        "p": raw,
        "adjusted": adjusted,
        "passed": passed,
        "directGap": overall[:, 1] - previous["expected"][:, 17],
    }


def report():
    if LOCK != PINS[7683]:
        raise ValueError("Changed display votes")
    return {
        "run": 7684,
        "registration": p.REG,
        "sources": [LOCK, PINS[7675]],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "One decision per display. Disagreement is semantic after reversing A and B. Comparisons against raw joint and additive difference. Direct gap uses answer-order-independent numeric priority.",
    }, evaluate(io.load(p.DEST, LOCK), io.load(src.file(7675, "score"), PINS[7675]))


if __name__ == "__main__":
    io.save(DEST, *report())
