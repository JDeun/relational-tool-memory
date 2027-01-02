"""R7070. Estimate expected mapped success and demand both sides of every input."""

import numpy as np
import rtm_repair_aliasbind_score as prior
import rtm_repair_iodelta_policy as policy
from rtm_repair_casewrite_score import CORRUPTION

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(7070, "score")
LOCK = "e25cc3e828d02acf70c6e6b02928de14fdcfd2552d8a5b11293c30935175bf0c"
COMMIT = "1fed485594790ec33ace7081c2dad47c6cd7be64"


def rates(choice, index, miss):
    if choice.shape != (2, 2, 10, 64) or not np.isin(choice, (-1, 0, 1)).all():
        raise ValueError("Invalid decisions")
    truth = 1 - 2 * index[:, 2]
    flipped = CORRUPTION[:, None, None, None]
    vote = (1 - flipped) * choice[None, :, 0] + flipped * choice[None, :, 1]
    return 0.5 + (0.5 - miss)[:, :, None, None, None, None] * vote[None, None] * truth


def paired(choice, index):
    cells = np.ravel_multi_index(index.T, (8, 2, 2, 2))
    if len(set(cells)) != 64:
        raise ValueError("Expected matched cases")
    signed = choice[:, 0] * (1 - 2 * index[:, 2])
    grid = signed[..., np.argsort(cells)].reshape(2, 10, 8, 2, 2, 2)
    return (grid == 1).all(4).mean((2, 3, 4))


def compare(rate, groups, passed):
    def gap(x):
        avg = x.mean(-1)
        return np.stack(
            [
                avg[..., 8] - avg[..., 3],
                avg[..., 8] - avg[..., 9],
                avg[..., 0] - avg[..., 1:8].max(-1),
            ],
            axis=-1,
        )

    core = rate[1, 1]
    gaps = gap(core)
    delta = gaps[0]
    leave = np.stack([gap(core[0][..., groups != g]) for g in range(8)])
    accepted = (
        passed[:, None]
        & (delta >= np.array([0.02, 0.02, 0.01]) - 1e-12)
        & (leave.min(0) > 1e-12)
    )
    return {
        "delta": delta,
        "leave": leave,
        "byCorruption": gaps,
        "accepted": accepted,
        "both": accepted.all(0),
    }


def report():
    if PINS[7069] != LOCK:
        raise ValueError("Changed votes")
    data = io.load(src.DEST, PINS[7066])
    old = io.load(prior.DEST, PINS[7040])
    fixed = io.load(policy.DEST, LOCK)
    index = data["index"]
    rate = rates(fixed["choice"], index, old["miss"])
    return {
        "run": 7070,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7040, 7066, 7069)],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": policy.METHODS,
        "rules": prior.RULES,
        "layout": "Rate axes: q, inspection rule, label corruption, backbone, reader, request. Paired requires two correct role signs per input without ties. Gap columns: raw writes vs disabled, raw writes vs whole, fitted writes vs best direct. Primary change .05, conflict inspection, intact labels.",
    }, {
        "rate": rate,
        "mean": rate.mean(-1),
        "corruption": CORRUPTION,
        "paired": paired(fixed["choice"], index),
        "byLanguage": np.stack(
            [rate[1, 1, 0][..., index[:, 1] == k].mean(-1) for k in range(2)]
        ),
        **compare(rate, index[:, 0], fixed["passed"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
