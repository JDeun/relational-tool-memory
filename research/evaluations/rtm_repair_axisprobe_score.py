"""R7076. Compare answer transfer, controls and two-record agreement."""

import numpy as np
import rtm_repair_aliasbind_score as prior
import rtm_repair_axisprobe_policy as policy
from rtm_repair_casewrite_score import CORRUPTION

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(7076, "score")
LOCK = "72db6e6ead94471bfc8ef30d43053ad90cc57a00845ad5014b302bb8718581ea"
COMMIT = "8986ffbf362d2b4e8a8801b3df6387487c8b5dbf"
DIRECT = (1, 2, 3, 4, 5, 6, 7, 10, 12)


def evaluate(choice, index, miss):
    if choice.shape != (2, 4, 13, 64) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Missing readers or invalid votes")
    truth = 1 - 2 * index[:, 2]
    p = CORRUPTION[:, None, None, None]
    vote = (1 - p) * choice[None, :, 0] + p * choice[None, :, 1]
    rate = 0.5 + (0.5 - miss)[:, :, None, None, None, None] * vote[None, None] * truth
    states = np.stack([choice[:, 0], choice[:, 2:].mean(1), choice[:, 1]], axis=-1)
    avg = 0.5 + (0.5 - miss[1, 1]) * (states * truth[:, None]).mean(-2)
    trust = avg[:, np.array([[8, 3, 11], [4, 3, 12]])]
    return rate, trust


def paired(choice, index):
    position = np.ravel_multi_index(index.T, (8, 2, 2, 2))
    if len(set(position)) != 64:
        raise ValueError("Expected distinct input pairs")
    hit = choice[:, 0] == (1 - 2 * index[:, 2])
    grid = hit[..., np.argsort(position)].reshape(2, 13, 8, 2, 2, 2)
    return grid.all(4).mean((2, 3, 4))


def compare(rate, trust, groups, passed):
    def gap(x):
        avg = x.mean(-1)
        focus = avg[..., 8]
        return np.stack(
            [
                focus - avg[..., 3],
                focus - avg[..., 9],
                focus - avg[..., DIRECT].max(-1),
            ],
            axis=-1,
        )

    core = rate[1, 1]
    gaps = gap(core)
    delta = gaps[0]
    leave = np.stack([gap(core[0][..., groups != g]) for g in range(8)])
    accepted = (
        passed[:, None]
        & (delta >= np.array([0.03, 0.03, 0.01]) - 1e-12)
        & (leave.min(0) > 1e-12)
    )
    means = trust.mean(-1)
    gain = means[:, :, 2] - means[:, :, :2].max(-1)
    return {
        "delta": delta,
        "leave": leave,
        "byCorruption": gaps,
        "accepted": accepted,
        "both": accepted.all(0),
        "trustDelta": gain,
        "trustAccepted": passed[:, None] & (gain >= 0.01 - 1e-12),
    }


def report():
    if PINS[7075] != LOCK:
        raise ValueError("Changed decisions")
    data = io.load(src.DEST, PINS[7072])
    old = io.load(prior.DEST, PINS[7040])
    fixed = io.load(policy.DEST, LOCK)
    index = data["index"]
    rate, trust = evaluate(fixed["choice"], index, old["miss"])
    return {
        "run": 7076,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7040, 7072, 7075)],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": policy.METHODS,
        "rules": prior.RULES,
        "layout": "R7070 rate, paired and primary conditions. Compare reader 8 with 3, 9 and best direct. Trust dimensions: model, answer write or direct score, always on/off/gated, clean/one pair inverted/full inversion.",
    }, {
        "rate": rate,
        "mean": rate.mean(-1),
        "corruption": CORRUPTION,
        "paired": paired(fixed["choice"], index),
        "trust": trust,
        "byLanguage": np.stack(
            [rate[1, 1, 0][..., index[:, 1] == k].mean(-1) for k in range(2)]
        ),
        **compare(rate, trust, index[:, 0], fixed["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
