"""R7423. Exact finite-horizon decision policies under unknown shared copy bias."""

from math import comb

import numpy as np
import rtm_repair_conflictaudit_policy as old

io, PINS = old.io, old.PINS
REG = "966586b5cf4d41b3ed526e16af5da3de461ab498"
COST = 0.01
LIMIT = 4
EPS = 1e-13


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-auditstop-{label}.json"


DEST = file(7423, "policy")


def states(d):
    return [
        (d, m, u, t - m, v)
        for t in range(LIMIT + 1)
        for m in range(t + 1)
        if m <= d and t - m <= 14 - d
        for u, v in np.ndindex(m + 1, t - m + 1)
    ]


def step(key, decision, match):
    d, m, u, n, v = key
    if decision == 1 and m < d:
        return d, m + 1, u + match, n, v
    if decision == 2 and n < 14 - d:
        return d, m, u, n + 1, v + match
    raise ValueError("Unavailable additional check")


def continuation(rows, channel, joint):
    # Unnormalized probabilities of an ordered prefix. No combinatorial factors here.
    _, m, u, n, v = np.array(rows).T[:, :, None, None]
    x, y = channel[:, 0], channel[:, 1]
    prefix = x**u * (1 - x) ** (m - u) * y**v * (1 - y) ** (n - v)
    mass = prefix.mean((1, 2))
    target = joint[:, 1:3] / joint[:, 1:3].sum(1, keepdims=True)
    correct = prefix.mean(1) @ target / 2
    diff = correct[:, 0] - correct[:, 1]
    keep = 0.5 + 0.5 * np.where(abs(diff) > EPS, np.sign(diff), 0)
    return mass, correct.max(1), keep


def solve(d, channel, joint, cost=COST):
    rows = states(d)
    pos = {row: i for i, row in enumerate(rows)}
    mass, stop, keep = continuation(rows, channel, joint)
    value = np.broadcast_to(stop[:, None], (len(rows), 2)).copy()
    action = np.zeros_like(value, dtype=np.int8)
    base = np.zeros((LIMIT + 1, LIMIT + 1))
    for i in reversed(range(len(rows))):
        row = rows[i]
        _, m, u, n, v = row
        base[m, n] += comb(m, u) * comb(n, v) * stop[i]
        if m + n == LIMIT:
            continue
        for choice, left in ((1, d - m), (2, 14 - d - n)):
            if left == 0:
                continue
            offer = (
                sum(value[pos[step(row, choice, hit)]] for hit in range(2))
                - cost * mass[i]
            )
            better = offer > value[i] + EPS
            if choice == 2 and m < d:
                better[1] = False
            value[i, better] = offer[better]
            action[i, better] = choice
    schedule = (0, 0)
    best = base[0, 0]
    for k in range(1, LIMIT + 1):
        for m in range(min(k, d), max(0, k + d - 14) - 1, -1):
            net = base[m, k - m] - k * cost
            if net > best + EPS:
                best = net
                schedule = (m, k - m)
    return np.array(rows), action, keep, np.array(schedule), np.r_[value[0], best]


def freeze(f):
    if not np.array_equal(f["copy"], np.arange(5) / 4):
        raise ValueError("Unexpected training grid")
    x = [solve(i, f["conditional"], f["joint"]) for i in range(15)]
    rows, actions, keep, schedules, values = zip(*x, strict=True)
    return {
        "states": np.concatenate(rows),
        "actions": np.concatenate(actions),
        "keep": np.concatenate(keep),
        "schedules": np.stack(schedules),
        "values": np.stack(values),
        "cost": np.array(COST),
    }


def report():
    return {
        "run": 7423,
        "registration": REG,
        "sources": [PINS[7417]],
        "layout": "Rows are available peer conflicts d, inspected conflicts m, H matches u, inspected agreements n, H matches v. Actions stop/conflict/agreement = 0/1/2 for full and conflict-first stopping. Keep is a decision on stopping. Static schedule by d with expected utility for full, restricted and static on training mixture.",
    }, freeze(io.load(old.DEST, PINS[7417]))


if __name__ == "__main__":
    io.save(DEST, *report())
