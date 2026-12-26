"""R7125. Recalculate actual replies, posterior actions, call costs and exact rates."""

import numpy as np
import rtm_repair_noisyaudit_score as score
from rtm_repair_farbank_tools import execute
from rtm_repair_noisyaudit_check import rebuild
from rtm_repair_noisyaudit_counts import totals

p = score.p
io, PINS = p.io, p.PINS
DEST = p.file(7125, "verify")


def check_budget(index, c, mask):
    slots = 2 * index[:, 0] + index[:, 1]
    live = np.stack([mask[..., slots == k].sum(-1) for k in range(16)], -1)
    past = np.zeros_like(live)
    past[:, :, :, 2:5] = 1
    past[:, :, :, 5] = (c <= 0)[:, None, None, :]
    past[:, :, :, 6:] = 1
    if live[:, :, :, 0].any() or not ((live + past)[:, :, :, 1:] == 1).all():
        raise ValueError("A branch exceeds or misses its quota")
    return live, past


def verify_actions(c, prob, action, state):
    # The signed outcome of a probe of input v in a world is the product
    # of its stored sign and the endpoint's sign. Recover probabilities with
    # integer hypothesis counts, without using the registered action table.
    prior = ((1, 1), (-1, -1), (-1, 1), (1, -1))
    expected = np.empty_like(prob)
    for w, v, b, k in np.ndindex(4, 2, 2, 16):
        sign = prior[w][v] * (1 - 2 * b)
        concordance = int(c[w, k])
        scale = 18 if abs(concordance) >= 4 else (13 if concordance else 10)
        mass = []
        for h, count in zip(prior, (7, 1, 1, 1), strict=True):
            matches = concordance * h[0] * h[1] > 0
            mass.append(
                count * (scale if matches else 20 - scale) * (4 if sign == h[v] else 1)
            )
        expected[w, v, b, k] = [
            (mass[0] + mass[3]) / sum(mass),
            (mass[0] + mass[2]) / sum(mass),
        ]
    labels = np.array([*prior, (0, 1), (1, 0), (0, -1), (-1, 0), (0, 0)])
    if not np.array_equal(expected, prob) or not np.array_equal(
        labels[state], action * np.array(prior)[:, None, None, None, None, :]
    ):
        raise ValueError("Inconsistent posterior or applied edit")


def report():
    data = io.load(p.prev.src.DEST, PINS[7117])
    fixed = io.load(p.prev.DEST, PINS[7120])
    checks = io.load(p.prev.src.file(7122, "verify"), PINS[7122])
    policy = io.load(p.DEST, PINS[7123])
    result = io.load(score.DEST, PINS[7124])
    c, state, mask, decision = rebuild(data, fixed)
    for k, x in (
        ("conflict", c),
        ("state", state),
        ("live", mask),
        ("decision", decision),
    ):
        if not np.array_equal(x, policy[k]):
            raise ValueError(f"Inconsistent {k}")
    verify_actions(c, policy["prob"], policy["action"], state)
    for k, v, b in np.ndindex(16, 2, 2):
        x = data["historyExample"][4 * k + v, 0]
        if execute(k // 2, b, x) != policy["historyReply"][k, v, b]:
            raise ValueError("Unexpected past response")
    for j, b in np.ndindex(128, 2):
        x = data["example"][j, 0]
        if execute(data["index"][j, 0], b, x) != policy["liveReply"][j, b]:
            raise ValueError("Unexpected live response")
    live, past = check_budget(data["index"], c, mask)
    alt = totals(decision, state, data["index"], checks["passed"])
    if set(alt) != set(result) or any(
        not np.array_equal(value, result[k]) for k, value in alt.items()
    ):
        raise ValueError("Incorrect tally")
    return {
        "run": 7125,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7117, 7120, 7122, 7123, 7124)],
        "layout": "Independent decisions, posterior and integer count checks. Branch usage by world, historical input, reply side, policy, slot. Matched is a decision count, not the number of independent requests.",
    }, {
        "matched": np.array(decision.size),
        "live": live,
        "past": past,
        "passed": checks["passed"],
        "both": alt["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
