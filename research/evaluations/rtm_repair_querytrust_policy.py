"""R7174. Transfer the same inspection decisions to query-conditioned predictions."""

import numpy as np
import rtm_repair_causeuse_policy as old
import rtm_repair_querybank_policy as panel

REG, io, PINS = panel.REG, panel.io, panel.PINS
POLICIES, READERS = old.POLICIES, panel.READERS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-querytrust-{label}.json"


DEST = file(7174, "policy")


def transfer(data, fixed, alpha, estimate, execute):
    replies, matches = old.cal.responses(data, execute)
    q = old.orientation.infer(
        data["historyExample"], data["gram"], fixed["labels"][:4], alpha
    )
    bank = fixed["bank"]
    if bank.shape != (2, 4, 25, 128) or not np.isin(bank, (-1, 0, 1)).all():
        raise ValueError("Missing updated model predictions")
    if not np.array_equal(bank[:, 0, [0, 23, 24]], fixed["choice"][:, [6, 7, 8]]):
        raise ValueError("Changed clean model controls")
    return {
        "replies": replies,
        "matches": matches,
        "q": q,
        "state": old.states(q, matches, estimate),
        "bank": bank,
    }


def report():
    from rtm_repair_querybank_tools import execute

    d = io.load(panel.src.DEST, PINS[7168])
    f = io.load(panel.DEST, PINS[7171])
    alpha = io.load(old.orientation.fit.DEST, PINS[7126])["alpha"]
    estimate = io.load(old.cal.DEST, PINS[7159])["estimate"]
    return {
        "run": 7174,
        "registration": REG,
        "sources": [PINS[n] for n in (7126, 7159, 7168, 7171)],
        "policies": POLICIES,
        "readers": READERS,
        "layout": "Same conditional corrections as R7162 with different archive inputs. The fixed state-specific reader bank is from R7171. No ticket target is visible.",
    }, transfer(d, f, alpha, estimate, execute)


if __name__ == "__main__":
    io.save(DEST, *report())
