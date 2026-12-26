"""R7217. Score all three use decisions at the same conditional inspection cost."""

import numpy as np
import rtm_repair_gainpair_score as base
import rtm_repair_useagain_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7217, "score")
LOCK = "ceb48ac5ed5678ed1a2745e349791ca872ebf5b42990081f5d973baeace83068"
COMMIT = "9f2a085c5c232105bc93ec2944c558c31b5c7bf7"
GAPS = ("fusion", "relation", "routedDirect", "staticDirect", "off")


routed = p.routed


def evaluate(index, bank, grid, state, mass, mode, passed):
    a = base.rates(index, routed(bank, grid), state, mass, mode)
    fixed = base.rates(index, np.concatenate((bank, grid), 2), state, mass)
    if passed.shape != (2,) or passed.dtype.kind != "b":
        raise ValueError("Missing checks")
    use = base.weights(mode, mass, 3).mean(2)
    # Count a final joint correction as correct only in orientation ++.
    cases = base.weights(3 * state + mode, mass, 12).mean(2)[..., :3]
    pool = base.subsets(a[:, 0].mean(1))
    static = base.subsets(fixed[:, 0].mean(1))
    comps = np.stack(
        (
            static[..., 46],
            static[..., 45],
            pool[..., 1:].max(-1),
            static[..., base.DIRECT].max(-1),
            static[..., 13],
        ),
        axis=-1,
    )
    delta = pool[..., 0, None] - comps
    clean = (a[:, 1, ..., 0] - fixed[:, 1, ..., 46]).mean(axis=(0, 1))
    ok = (delta[0] >= np.array([0.01, 0.01, 0.01, 0.01, 0.03]) - p.EPS) & (
        delta[1:].min(0) > p.EPS
    )
    adopted = ok.all(1) & (clean >= -0.005 - p.EPS) & passed
    return {
        "mean": a.mean(0),
        "usage": use,
        "correctMass": cases,
        "delta": delta,
        "cleanGap": clean,
        "accepted": ok,
        "adopted": adopted,
        "both": np.asarray(adopted.all()),
    }


def report():
    if PINS[7216] != LOCK:
        raise ValueError("Use modes changed")
    f = io.load(p.DEST, LOCK)
    grid = io.load(p.grid.DEST, PINS[7213])["grid"]
    d, b, _, state, mass, passed = base.inputs()
    if not np.array_equal(f["branches"], routed(b["bank"], grid)):
        raise ValueError("Changed use branches")
    result = evaluate(d["index"], b["bank"], grid, state, mass, f["mode"], passed)
    return {
        "run": 7217,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7201, 7204, 7206, 7207, 7210, 7213, 7216)],
        "freeze": LOCK,
        "commit": COMMIT,
        "gaps": GAPS,
        "layout": "Mean by mixture, persistence, model, internal rule plus 81 routed external controls. Usage and joint probability of each mode and both labels correct. Delta rows: all then each omission. Clean gap uses initially accurate labels after the same selective inspection.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
