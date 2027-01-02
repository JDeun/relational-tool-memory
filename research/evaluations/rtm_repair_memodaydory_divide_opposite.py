"""Post-seal score attribution for the paired soft write and its reversal."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_opposite as op
from rtm_repair_memodaydory_opposite_check import verify


def dissect(scores, yes, active, numeric, conflict):
    oparts, votes, reachable = op.decompose(scores)
    n = len(scores)
    for m in (active, numeric, conflict):
        if type(m) is not np.ndarray or m.dtype != np.bool_ or m.shape != (n,):
            raise ValueError("Missing or malformed pair class")
    units = op.credit(scores, yes)
    if not np.array_equal(conflict, yes[:, 0] ^ yes[:, 1]):
        raise ValueError("Invalid conflict grouping")
    if not verify(scores, oparts, votes, reachable, yes, units):
        raise ArithmeticError("Component audit failed")
    if (scores[~active] != scores[~active, :1]).any() or units[~active].any():
        raise ValueError("Inactive pairs must be identical")

    def split(mask):
        use = mask & active
        if not use.any():
            raise ValueError("Empty diagnostic class")
        good = (scores[use] > 0) == yes[use, None, :]
        fixed = good[:, 1] & ~good[:, 0]
        lost = ~good[:, 1] & good[:, 0]
        changes = units[use].sum((0, 2))
        if changes.sum() != 24 * (fixed.sum() - lost.sum()):
            raise ArithmeticError("Vote accounting failed")
        hits = good.sum((0, 2))
        return {
            **op.summary(scores[use], oparts[use], votes[use], reachable[use]),
            "hits": hits.tolist(),
            "fixed": int(fixed.sum()),
            "lost": int(lost.sum()),
            "netTimes24": changes.tolist(),
            "unreachableBothCorrect": ((~reachable[use]) & good[:, 1:].all(2))
            .sum(0)
            .tolist(),
        }

    return {
        "inactive": int((~active).sum()),
        "active": split(active),
        "numeric": split(numeric),
        "category": split(~numeric),
        "conflict": split(conflict),
        "invariant": split(~conflict),
        "byPairTimes24": units.tolist(),
        "reachable": reachable.tolist(),
    }


def report(folder, seal):
    # This report is secondary, and requires every preceding audit in sequence.
    prior = json.loads((folder / "undo.json").read_text())
    if prior.get("seal") != seal:
        raise ValueError("Expected an audited undo record")
    from rtm_repair_memodaydory_divide_undo import audit

    if prior != audit(folder, seal):
        raise ValueError("Primary replay or undo record mismatch")
    raw = io.load(folder / "divide.json", seal)
    from rtm_repair_memodaydory_divide_prepare import TEST, targets

    yes, conflict, _ = targets(TEST)
    scores = raw["scores"][[8, 19, 20]].reshape(3, 32, 2).transpose(1, 0, 2)
    signal = raw["signal"].ravel()
    if signal.sum() != 24:
        raise ValueError("Wrong active population")
    result = dissect(
        scores, yes.reshape(32, 2), signal, raw["numeric"].ravel(), conflict.ravel()
    )
    return {
        "seal": seal,
        "registration": op.REG,
        "arms": [8, 19, 20],
        "components": list(op.PARTS),
        "verified": True,
        **result,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
