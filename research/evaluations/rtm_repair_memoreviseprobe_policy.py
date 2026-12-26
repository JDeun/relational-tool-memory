"""R7867. Learn which observations can distinguish implementations on older tools."""

import numpy as np
import rtm_repair_memocalc_data as dev
import rtm_repair_memoreviseorder_policy as order
from rtm_repair_memofieldaudit_policy import law

io, PINS, src = order.io, order.PINS, order.src
REG = "05e74398109c04cfc65f62f65b5e76c3a5aba61e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoreviseprobe-{label}.json"


DEST = file(7867, "policy")
RATES = order.RATES
NAMES = (
    "estimated change",
    "audit",
    "relevance",
    "random",
    "inverse",
    "known change",
    "known error",
    "none",
)


def design(x):
    if x.shape[-1] != 19 or not np.isfinite(x).all():
        raise ValueError("Bad evidence")
    return np.concatenate([np.ones_like(x[..., :1]), abs(x)], -1)


def fit(runs, training):
    x = design(training.reshape(64, 2, 2, 2, 2, 3, 19)[:, :, :, 0, 0, 0, :]).reshape(
        -1, 20
    )
    y = (runs[:, :2, 1] != runs[:, :2, 2]).repeat(2)
    return np.linalg.solve(x.T @ x + np.eye(20), x.T @ y)


def prefer(gap):
    return 0.5 + 0.5 * ((gap > 1e-10).astype(float) - (gap < -1e-10))


def select(ability):
    if ability.shape != (64, 2, 2, 2, 2) or not ((ability >= 0) & (ability <= 1)).all():
        raise ValueError("Invalid estimates")
    a, b = ability.reshape(-1, 2).T[..., None]
    i, j = np.indices((13, 13)).reshape(2, -1)
    old, new = RATES.T
    mass = (law(12, old)[:, None] * law(12, new)[None, :]).reshape(-1, 5)
    chosen = prefer((i + 1) * a - (j + 1) * b) @ mass
    values = np.broadcast_arrays(
        chosen,
        prefer(i - j) @ mass,
        prefer(a - b),
        np.full_like(old, 0.5),
        1 - chosen,
        prefer(old * a - new * b),
        prefer(old - new),
    )
    return np.stack(values, -1).reshape(64, 2, 2, 2, 5, 7).clip(0, 1)


def policy(runs, d):
    coef = fit(runs, d["trainKey"])
    ability = (design(d["testKey"][..., 0, :2, :]) @ coef).clip(0, 1)
    older = select(ability)
    np.testing.assert_allclose(
        ability[:, :, 0, :, 1], ability[:, :, 1, :, 1], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        ability[:, :, :, 0, 0], ability[:, :, :, 1, 0], atol=1e-12, rtol=0
    )
    return {"coef": coef, "ability": ability, "older": older, "rates": RATES}


def report():
    d = io.load(src.DEST, PINS[7858])
    runs = io.load(dev.DEST, PINS[7822])["runs"]
    return {
        "run": 7867,
        "registration": REG,
        "sources": [PINS[7822], PINS[7858]],
        "policies": NAMES,
        "layout": "Old-record refresh probability by tool, order, observed versions, regime, policy. No refresh is a separate control.",
    }, policy(runs, d)


if __name__ == "__main__":
    io.save(DEST, *report())
