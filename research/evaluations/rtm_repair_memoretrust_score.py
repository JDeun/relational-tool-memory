"""R7763. Expected task scores and recovery of trust after source reversals."""

import numpy as np
import rtm_repair_memoretrust_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
LOCK = "d1c9faa415ae0c1f5c9a77a3b79530893cda444ca6d7f717e815b797b7d45ad4"
COMMIT = "da1f1b0355b1bc3686083d0912f20ca9682df781"
DEST = p.file(7763, "score")


def adjusted(diff):
    signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
    return holm((abs(signs @ diff) >= abs(diff.sum(1))[:, None] - 1e-12).mean(1))


def evaluate(y, z):
    obs = y["riskgroups"]
    if obs.shape != (2, 5, 2, 16, 3, 5) or not ((obs >= 0) & (obs <= 1)).all():
        raise ValueError("Invalid readout")
    state = z["state"]
    if state.shape != (4, 4, 2, 2, 64, 3) or not (state >= 0).all():
        raise ValueError("Invalid action distribution")
    np.testing.assert_allclose(state.sum(-1), 1, atol=2e-13, rtol=0)
    np.testing.assert_array_equal(z["flip"], p.schedule())
    np.testing.assert_array_equal(z["risk"], p.RISKS)
    np.testing.assert_allclose(obs[0, ..., 1], obs[1, ..., 1], atol=1e-12, rtol=0)
    # Express all actions relative to the actual polarity. Column one
    # remains a margin choice regardless of the order of the two risks.
    flip = z["flip"][None, :, :, None, :, None]
    actual = np.where(flip, state[..., ::-1], state)
    high = actual[..., 0] + actual[..., 1] / 2
    fixed = np.eye(3)[[1, 0, 0]]
    ctrl = np.broadcast_to(fixed[:, None, :], (4, 4, 2, 3, 64, 3)).copy()
    ctrl[:, :, :, 1:2] = np.where(flip, ctrl[:, :, :, 1:2, :, ::-1], ctrl[:, :, :, 1:2])
    policy = np.concatenate([actual, ctrl], 3)
    blocks = policy.reshape(4, 4, 2, 5, 4, 16, 3).mean(5)
    reward = np.stack([obs[0, 1:, ..., 2], obs[0, 1:, ..., 1], obs[1, 1:, ..., 2]], -1)
    groups = np.einsum("rsipwa,rmgka->rsiwmgkp", blocks, reward)
    after = groups[:, 1, :, 2:].mean((0, 1, 2))
    stable = groups[:, 0].mean((0, 1, 2))
    diff = after[:, :, 0, :1] - after[:, :, 0, 1:3]
    others = after[:, :, :1, 0] - after[:, :, 1:, 0]
    gain = diff.mean(1)
    gap = others.mean(1)
    hold = (stable[:, :, 0, 0] - stable[:, :, 0, 1]).mean(1)
    a, b = adjusted(diff), adjusted(others)
    keep = (a <= 0.05).all(1) & (gain >= 0.005).all(1) & (hold >= -0.01)
    superior = (b <= 0.05).all(1) & (gap >= 0.01).all(1)
    segment = high[:, 2, :, :, 32:48]
    delay = np.where(segment > 0.5 + 1e-12, np.arange(16), 16).min(-1)
    return {
        "groups": groups,
        "actualHigh": high,
        "after": after,
        "stable": stable,
        "gain": gain,
        "gap": gap,
        "hold": hold,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
        "delay": delay,
        "reuse": segment.mean(-1),
    }


def report():
    if PINS[7762] != LOCK:
        raise ValueError("Altered action states")
    return {
        "run": 7763,
        "registration": p.REG,
        "sources": [PINS[7760], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Four spreads, schedules, two initial polarities, four 16-turn blocks, backbone, family, reader and policy (bounded, cumulative, margin, reported, true higher risk). Delay counts steps after the second 16-step reversal until probability of auditing the true higher risk first exceeds one half, right censored at 16. Sign flip comparisons use 1e-12 tolerance.",
    }, evaluate(io.load(p.src.file(7760, "score"), PINS[7760]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
