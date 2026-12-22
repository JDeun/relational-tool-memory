"""R7762. Propagate source trust using only feedback from the one selected check."""

import numpy as np
import rtm_repair_memoallocshift_policy as src

io, PINS = src.io, src.PINS
REG = "f6265fac65c70f61ffe5a499345ee93964c6b910"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoretrust-{label}.json"


DEST = file(7762, "policy")
PERIODS = np.array([64, 32, 16, 8])
RISKS = np.array([[20, 30], [15, 35], [10, 40], [5, 45]])


def schedule():
    return np.arange(2)[None, :, None] ^ (np.arange(64) // PERIODS[:, None, None] % 2)


def law(high, low, cap):
    # 32 environments in parallel. Choose an arm before branching on its change.
    if (
        high.shape != low.shape
        or high.ndim != 2
        or not 1 <= cap <= 192
        or not all(
            np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 for x in (high, low)
        )
    ):
        raise ValueError("Invalid rates or horizon")
    axis = np.arange(-cap, cap + 1)
    probs = np.zeros((len(high), len(axis)))
    probs[:, cap] = 1.0
    choose_high = np.where(axis >= 3, 1.0, np.where(axis <= -3, 0.0, 0.5))
    actions = np.stack([axis >= 3, abs(axis) < 3, axis <= -3], 1).astype(float)
    trace = []
    for ph, pl in zip(high.T, low.T, strict=True):
        trace.append(probs @ actions)
        updated = np.zeros_like(probs)
        for step, q, r in (
            (3, choose_high, ph),
            (-1, choose_high, 1 - ph),
            (-3, 1 - choose_high, pl),
            (1, 1 - choose_high, 1 - pl),
        ):
            dest = np.clip(axis + step, -cap, cap) + cap
            np.add.at(updated.T, dest, (probs * q * r[:, None]).T)
        probs = updated
    out = np.stack(trace, 1)
    np.testing.assert_allclose(out.sum(2), 1.0, rtol=0, atol=2e-13)
    return out


def policy():
    flip = schedule()
    lo, hi = RISKS.T[:, :, None, None, None] / 100
    high = np.where(flip, lo, hi).reshape(-1, 64)
    low = np.where(flip, hi, lo).reshape(-1, 64)
    state = np.stack([law(high, low, c) for c in (6, 192)], 1).reshape(
        4, 4, 2, 2, 64, 3
    )
    return {"state": state, "flip": flip, "risk": RISKS, "periods": PERIODS}


def report():
    return {
        "run": 7762,
        "registration": REG,
        "sources": [],
        "layout": "Actions before feedback, in order follow report, ignore and use margin, invert report. Risk, schedule, initial direction, bound (6 or effectively unlimited), time, action. Only the selected request can update the score.",
    }, policy()


if __name__ == "__main__":
    io.save(DEST, *report())
