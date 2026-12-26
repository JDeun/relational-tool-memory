"""Precommitted reader calibration, reliability attenuation and decisions."""

import numpy as np
import rtm_dispatch_choice_audit as audit
import rtm_dispatch_plan as p

ARMS = (
    "joint",
    "episode",
    "relation",
    "off",
    "external",
    "linear",
    "code",
    "always",
    "ignore",
)
HISTORY = np.array([0, 2, 4, 6])
Q = (HISTORY + 0.5) / 7
T = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])


def balance(logits):
    margin = logits[..., 0] - logits[..., 1]
    return (margin[..., 0] - margin[..., 1]) / 2


def orient(value):
    return np.stack([value, -value])


def margins(v, index):
    # Preserve the random test order. Only unmix rows used for calibration.
    signs = np.array([1.0, -1.0])[:, None]
    score = balance(v["logits"][:2])
    a = v["features"]
    labels = np.tile([1.0, -1.0], 20)
    w = np.linalg.solve(a[:40].T @ a[:40] + np.eye(3), a[:40].T @ labels)
    arms = np.stack(
        [
            score[:, 0],
            score[:, 1],
            score[:, 2],
            orient(v["raw"]),
            orient(v["direct"]),
            orient(a @ w),
            orient(v["code"]),
        ]
    )
    calib = arms[:, :, index]
    y = signs * np.tile([1.0, -1.0], 8)
    losses = np.logaddexp(0, -calib[:, None] * T[None, :, None, None] * y).mean((2, 3))
    temp = T[losses.argmin(-1)]
    return {"margins": arms, "linear": w, "validation": losses, "scale": temp}


def states(p_sender):
    z = np.asarray(p_sender)
    if not (np.isfinite(z).all() and ((0 <= z) & (z <= 1)).all()):
        raise ValueError("Invalid sender probability")
    return np.stack(
        [
            np.full_like(z, 0.17, dtype=float),
            0.7 * (1 - z),
            0.7 * z,
            np.full_like(z, 0.13, dtype=float),
        ],
        axis=-1,
    )


def inspect(prob):
    bits, status = p.assumptions()
    k, zero, one = p.STEPS.T
    action = np.where(bits[k], one[:, None], zero[:, None])
    cost = (p.COST[status[:, np.arange(4), action]] + p.FEE * (k[:, None] != 0)) / 100
    values = np.einsum("...s,fks->...fk", prob, cost)
    optimal = values.min(-1)
    pick = (values <= optimal[..., None] + 1e-13).argmax(-1)
    choice = p.STEPS[pick]
    charged = np.take_along_axis(values, pick[..., None], axis=-1)[..., 0]
    gap = audit.check(prob, choice, charged)
    return {"decisions": choice, "planned": charged, "regret": np.asarray(gap)}


def attenuate(orientations, q):
    if (
        orientations.shape[-2] != 2
        or np.ndim(q) != 1
        or not ((q >= 0) & (q <= 1)).all()
    ):
        raise ValueError("Need two orientations and a vector of trust levels")
    sign = (q < 0.5).astype(int)
    return 0.5 + 0.5 * np.tanh(orientations[..., sign, :] / 2) * abs(2 * q[:, None] - 1)


def plan(m):
    scaled = m["margins"] * m["scale"][:, None, None]
    p1 = attenuate(scaled, Q)
    always = attenuate(scaled[:1], np.ones_like(Q))
    ignore = attenuate(scaled[:1], np.full_like(Q, 0.5))
    y = np.concatenate([p1, always, ignore])
    prob = states(y)
    return {"sender": y, "prob": prob, **inspect(prob)}
