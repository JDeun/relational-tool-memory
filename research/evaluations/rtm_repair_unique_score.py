"""R7085. Test fixed writes on examples without repeated inputs."""

import numpy as np
import rtm_repair_aliasbind_score as prior
import rtm_repair_unique_policy as policy
from rtm_repair_casewrite_score import CORRUPTION

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(7085, "score")
LOCK = "03b5fc32edb1d7ba31abd189c7be46df22289efc7df79d4fa6d86e79b4546c02"
COMMIT = "356e5e0e2c3f07f22d3099125bbacd7f68b615a7"
DIRECT = (1, 2, 3, 4, 5, 6, 7, 10, 12, 13, 14)


def evaluate(choice, index, miss):
    if choice.shape != (2, 4, 15, 256) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Missing readers or invalid votes")
    truth = 1 - 2 * index[:, 2]
    p = CORRUPTION[:, None, None, None]
    vote = (1 - p) * choice[None, :, 0] + p * choice[None, :, 1]
    rate = 0.5 + (0.5 - miss)[:, :, None, None, None, None] * vote[None, None] * truth
    states = np.stack([choice[:, 0], choice[:, 2:].mean(1), choice[:, 1]], axis=-1)
    avg = 0.5 + (0.5 - miss[1, 1]) * (states * truth[:, None]).mean(-2)
    trust = avg[:, np.array([[8, 3, 11], [4, 3, 12]])]
    return rate, trust


def compare(rate, trust, groups, passed):
    def gap(x):
        avg = x.mean(-1)
        focus = avg[..., 9]
        return np.stack(
            [
                avg[..., 8] - avg[..., 3],
                focus - avg[..., 8],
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
        & (delta >= np.array([0.03, 0.02, 0.01]) - 1e-12)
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
    if PINS[7084] != LOCK:
        raise ValueError("Changed decisions")
    data = io.load(src.DEST, PINS[7081])
    old = io.load(prior.DEST, PINS[7040])
    fixed = io.load(policy.DEST, LOCK)
    index = data["index"]
    rate, trust = evaluate(fixed["choice"], index, old["miss"])
    return {
        "run": 7085,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7040, 7081, 7084)],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": policy.METHODS,
        "rules": prior.RULES,
        "layout": "As R7076 on distinct requests. Contrast 8 with 3, 9 with 8, 9 with best direct. Match by model and label state compares combined write with its external slope. Trust dimensions: model, answer write or direct score, always on/off/gated, clean/one pair inverted/full inversion.",
    }, {
        "rate": rate,
        "mean": rate.mean(-1),
        "corruption": CORRUPTION,
        "match": (fixed["choice"][:, :, 9] == fixed["choice"][:, :, 14]).mean(-1),
        "trust": trust,
        "byLanguage": np.stack(
            [rate[1, 1, 0][..., index[:, 1] == k].mean(-1) for k in range(2)]
        ),
        **compare(rate, trust, index[:, 0], fixed["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
