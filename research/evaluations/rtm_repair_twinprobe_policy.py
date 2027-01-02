"""R7333. Reallocate all 32 calls to distinct target inputs and fit the paired count law."""

import math

import numpy as np
import rtm_repair_monitorfit_policy as p

io, PINS, H = p.io, p.PINS, p.H
REG = "aabb7e15a1f3da7776e4656e18df703b94da7f81"
SOURCES = (7321, 7327)
HIST = np.array([(i, j, 15 - i - j) for i in range(16) for j in range(16 - i)])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-twinprobe-{label}.json"


DEST = file(7333, "policy")


def law(env):
    q, e = env.T
    other = (1 - q) / 3
    plus = q * (1 - e) ** 2 + other * (e**2 + 2 * e * (1 - e))
    minus = q * e**2 + other * ((1 - e) ** 2 + 2 * e * (1 - e))
    rates = np.stack([plus, 1 - plus - minus, minus], 1)
    coef = np.array(
        [math.comb(15, int(i)) * math.comb(15 - int(i), int(j)) for i, j, _ in HIST]
    )
    distribution = coef * (rates[:, None] ** HIST).prod(-1)
    return rates, distribution


def decide(q, matches):
    if (
        q.shape != (8, 4, 16)
        or not ((q >= 0) & (q <= 1)).all()
        or matches.shape != (8, 4, 2, 2, 16)
        or not np.isin(matches, (-1, 1)).all()
    ):
        raise ValueError("Incomplete views")
    forecast = law(p.GRID)[1].T
    posterior = forecast / forecast.sum(1, keepdims=True)
    plans = np.stack(
        [
            posterior,
            np.full_like(posterior, 1 / 12),
            np.broadcast_to((p.GRID == [0.7, 0.2]).all(1), posterior.shape),
        ],
        axis=1,
    )
    a, e = p.GRID.T
    prior = np.repeat(((1 - a) / 3)[:, None], 4, 1)
    prior[:, 0] = a
    state = np.empty((8, 136, 4, 2, 2, 16, 5), np.int8)
    factors = []
    for observation in H:
        likelihood = np.where(
            observation == H, 1 - e[:, None, None], e[:, None, None]
        ).prod(-1)
        factors.append(plans @ (prior * likelihood))
    table = np.array(factors)
    for w, b, t in np.ndindex(4, 2, 2):
        signs = np.stack([matches[:, w, 0, b], matches[:, w, 1, t]], -1)
        code = (signs[..., None, :] == H).all(-1).argmax(-1)
        kernel = np.stack([q[:, w], q[:, w], 1 - q[:, w], 1 - q[:, w]], -1)
        weights = kernel[:, :, None, None] * table[code]
        keep = weights @ (H == 1) / weights.sum(-1, keepdims=True)
        edit = np.ones((8, 16, 136, 5, 2), np.int8)
        edit[..., :3, :] = np.where(keep >= 0.5 - 1e-12, 1, -1)
        edit[..., 3, :] = signs[:, :, None, :]
        corrected = (edit * H[w])[..., None, :]
        state[:, :, w, b, t] = (corrected == H).all(-1).argmax(-1).swapaxes(1, 2)
    return {"posterior": posterior, "mean": posterior @ p.GRID, "state": state}


def report():
    obs = p.observations()
    return {
        "run": 7333,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Panel, other count histogram, initial orientation, errors on inputs 0 and 1, slot, action. Two calls per slot with no separate monitor. Actions learn mixture, uniform mixture, fixed .7/.2, copy, leave intact.",
    }, {**obs, **decide(obs["q"], obs["matches"]), "histogram": HIST}


if __name__ == "__main__":
    io.save(DEST, *report())
