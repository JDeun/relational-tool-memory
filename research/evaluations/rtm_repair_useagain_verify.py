"""R7218. Replay observed-only routing and integrate the joint mode and edit law."""

import numpy as np
import rtm_repair_useagain_score as score
from rtm_repair_gainpair_counts import rates, usage
from rtm_repair_gainpair_verify import DIRECT, compare, pool
from rtm_repair_useagain_check import rebuild

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7218, "verify")


def audit(f, q, c, calls, state):
    confidence = rebuild(q, c, calls, state)
    mode = (confidence >= 0.5 - 1e-12).astype(int) + (confidence >= 0.75 - 1e-12)
    if not np.array_equal(f["mode"], mode) or not np.allclose(
        f["confidence"], confidence, rtol=0, atol=1e-12
    ):
        raise ValueError("Unobserved or misrouted use")
    return mode


def verify(index, bank, grid, state, mass, mode, passed):
    votes = np.concatenate([bank, grid], axis=2)
    # Independently map each route to its static reader index.
    columns = np.full((3, 82), 13, dtype=int)
    columns[1:, 0] = (45, 46)
    for i in range(81):
        columns[1, i + 1] = 68 + 9 * (i // 9)
        columns[2, i + 1] = 68 + i
    active = rates(index, votes[:, :, columns], state, mass, mode)
    baseline = rates(index, votes, state, mass)
    selected = pool(active[:, 0].mean(1))
    reference = pool(baseline[:, 0].mean(1))
    old = reference[..., DIRECT].max(-1)
    others = np.stack(
        [
            reference[..., 46],
            reference[..., 45],
            selected[..., 1:].max(-1),
            old,
            reference[..., 13],
        ],
        -1,
    )
    gap = selected[..., 0, None] - others
    clean = active[:, 1, ..., 0].mean((0, 1)) - baseline[:, 1, ..., 46].mean((0, 1))
    ok = (gap[0] + 1e-12 >= 0.01) & np.all(gap[1:] > 1e-12, axis=0)
    ok[:, -1] &= gap[0, :, -1] + 1e-12 >= 0.03
    adopt = np.all(ok, axis=-1) & passed & (clean + 0.005 >= -1e-12)
    # Count the event that both records are correct in each use mode.
    use = usage(mode, mass)
    correct = np.stack(
        [
            usage(((mode == j) & (state == 0)).astype(int), mass)[..., 1]
            for j in range(3)
        ],
        -1,
    )
    return {
        "mean": active.mean(0),
        "usage": use,
        "correctMass": correct,
        "delta": gap,
        "cleanGap": clean,
        "accepted": ok,
        "adopted": adopt,
        "both": np.asarray(adopt.all()),
    }


def report():
    f = io.load(p.DEST, PINS[7216])
    q = io.load(p.stop.src.DEST, PINS[7207])["q"]
    c = io.load(p.old.cal.DEST, PINS[7159])["estimate"][1]
    calls = io.load(p.stop.DEST, PINS[7210])["calls"][..., 1, :]
    grid = io.load(p.grid.DEST, PINS[7213])["grid"]
    d, b, _, state, mass, passed = score.base.inputs()
    mode = audit(f, q, c, calls, state)
    result = io.load(score.DEST, PINS[7217])
    compare(result, verify(d["index"], b["bank"], grid, state, mass, mode, passed))
    return {
        "run": 7218,
        "registration": p.REG,
        "sources": [
            PINS[n]
            for n in (7159, 7160, 7201, 7204, 7206, 7207, 7210, 7213, 7216, 7217)
        ],
        "layout": "Rebuild use modes from observations, check no lookahead and count every joint event by group, including initially accurate history and group omissions.",
    }, {
        "matched": np.array([mode.size, result["mean"].size]),
        "both": result["both"],
        "adopted": result["adopted"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
