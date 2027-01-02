"""R7149. Independent transition, one-call attribution and follow-up counts."""

import numpy as np
import rtm_repair_deferkeep_score as score
from rtm_repair_deferkeep_check import reconstruct
from rtm_repair_deferkeep_counts import totals
from rtm_repair_noisyaudit_counts import _mix

p = score.p
io, PINS = score.io, score.PINS
DEST = p.file(7149, "verify")


def split(past, index):
    # Under a live check the uninspected tickets in its slot cannot change.
    slot = 2 * index[:, 0] + index[:, 1]
    live = past["live"]
    count = np.stack([live[..., slot == k].sum(-1) for k in range(16)], -1)
    original = past["state"][:, :, :, 0:1]
    if (
        (count > 1).any()
        or count[:, :, :, 0].any()
        or ((count == 1) & (past["state"] != original)).any()
    ):
        raise ValueError("Unbudgeted observation or live edit")
    signs = past["decision"]
    truth = np.where(index[:, 2] == 0, 1, -1)
    points = np.where(signs == truth, 2, np.where(signs == 0, 1, 0))
    gains = points - points[:, :, :, :, :1]
    actual = _mix(points.sum((2, 6)))
    immediate = (count[..., slot] == 1)[None, ..., None, :]
    if np.any(immediate & ~live[None, ..., None, :] & (gains != 0)):
        raise ValueError("Shared the result with another ticket")
    direct = _mix(np.where(immediate, gains, 0).sum((2, 6)))
    rest = actual - actual[:, :, :, :1] - direct
    method = [*range(11), 10, 10, 10]
    return actual[:, :, :, method] / 51200, np.stack([direct, rest], axis=-1)[
        :, :, :, method
    ] / 51200


def report():
    past = io.load(p.first.DEST, PINS[7138])
    first = io.load(p.first.current.src.DEST, PINS[7132])
    data = io.load(p.future.src.DEST, PINS[7141])
    for k in ("historyIndex", "historyExample", "receipt", "gram", "beta"):
        if not np.array_equal(first[k], data[k]):
            raise ValueError("The two panels do not share memory")
    fixed = io.load(p.future.DEST, PINS[7144])
    passed = io.load(p.future.src.file(7146, "verify"), PINS[7146])["passed"]
    policy = io.load(p.DEST, PINS[7147])
    result = io.load(score.DEST, PINS[7148])
    state, decision = reconstruct(past, fixed, data["index"])
    for key, x in (
        ("state", state),
        ("decision", decision),
        ("firstPolicy", [*range(11), 10, 10, 10]),
    ):
        if not np.array_equal(policy[key], x):
            raise ValueError(f"Incorrect {key}")
    expected = totals(
        decision, state, data["index"], policy["mix"], policy["noise"], passed
    )
    expected["initial"], expected["contribution"] = split(past, first["index"])
    if result.keys() != expected.keys() or not all(
        np.array_equal(result[k], x) for k, x in expected.items()
    ):
        raise ValueError("Different aggregation")
    return {
        "run": 7149,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7132, 7138, 7141, 7144, 7146, 7147, 7148)],
        "layout": "Transitions rebuilt from posterior probabilities. Separate effects of the inspected live answer and historical corrections, checked against independent integer mixture counts.",
    }, {
        "matched": np.array(decision.size),
        "states": np.array(state.size),
        "both": expected["both"],
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
