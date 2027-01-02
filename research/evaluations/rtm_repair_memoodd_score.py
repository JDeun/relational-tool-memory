"""R7636. Test the four-sign internal readout on the original eight families."""

import numpy as np
import rtm_repair_memoodd_policy as p
from rtm_repair_memojoin_score import holm, signs

io, PINS = p.io, p.PINS
LOCK = "9152068066f9840975f6b599b7da4ae8ef7caa8737eb01002838e37301589a43"
COMMIT = "97abe5698f2b5e8bc0c451df026f5ca093821539"
DEST = p.src.file(7636, "score")


def evaluate(z):
    vote = z["vote"]
    if (
        vote.shape != (2, 32, 8, 4, 11)
        or vote.dtype.kind != "i"
        or not np.isin(vote, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid four-world votes")
    target = signs().reshape(1, 32, 8, 4, 1)
    points = (1 + target * vote).reshape(2, 8, 4, 2, 4, 4, 11)
    groups = points.mean((2, 3, 4, 5)) / 2
    language = points.mean((1, 2, 4, 5)) / 2
    overall = groups.mean(1)
    # Normalized edits are diagnostic only. Test eight contrasts per backbone.
    diff = groups[..., :1] - groups[..., 1:9]
    gain = diff.mean(1)
    flip = 1 - 2 * ((np.arange(256)[:, None] >> np.arange(8)) & 1)
    raw = (abs(flip @ diff) >= abs(diff.sum(1))[:, None]).mean(1)
    passed = (
        (raw <= 0.05) & (gain >= 0.02) & (language[..., :1] > language[..., 1:9]).all(1)
    )
    return {
        "expected": overall,
        "groups": groups,
        "language": language,
        "gain": gain,
        "p": raw,
        "adjusted": holm(raw),
        "jointP": raw.max(),
        "passed": passed,
    }


def report():
    if LOCK != PINS[7635]:
        raise ValueError("Changed four-sign choices")
    return {
        "run": 7636,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Eight exact two-sided family comparisons per model. The joint claim requires all sixteen contrasts to pass. Holm adjustments are reported for individual contrasts. The last two columns are diagnostics.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
