"""R5878. Paired histories identify the scope of a code change despite identical marginals."""

from itertools import product
from math import comb

import numpy as np
import rtm_prefix_transfer_data as data

REG = "4a8226086c2cdcf7ce6831bd6910b2d8daa5ebdb"
io = data.io
DEST = data.file(5878, "scope")
RULES = ("never", "local", "half", "all", "binary", "grid", "oracle")
Q = 0.25
PRICE = 0.04


def grid():
    rho = np.arange(5) / 4
    count = np.arange(7)
    d = 2 * Q * (1 - Q) * (1 - rho[:, None])
    mass = (
        np.array([comb(6, int(k)) for k in count]) * d**count * (1 - d) ** (6 - count)
    )
    binary = mass[-1] / (mass[0] + mass[-1])
    mean = (rho @ mass) / mass.sum(0)
    rates = np.stack(
        np.broadcast_arrays(0.0, 0.0, 0.5, 1.0, binary, mean, rho[:, None]), axis=1
    )
    bits = np.array(list(product((0, 1), repeat=4)), dtype=np.uint8)
    pop = bits.sum(axis=1)
    independent = Q**pop * (1 - Q) ** (4 - pop)
    shared = (pop == 0) * (1 - Q) + (pop == 4) * Q
    worlds = (1 - rho[:, None]) * independent + rho[:, None] * shared
    np.testing.assert_allclose(worlds.sum(1), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose(worlds @ bits, Q, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        worlds @ (bits[:, 0] != bits[:, 1]), d[:, 0], atol=1e-14, rtol=0
    )
    np.testing.assert_array_equal(
        rates[:, :6], np.broadcast_to(rates[:1, :6], rates[:, :6].shape)
    )
    return {"rho": rho, "mass": mass, "rates": rates, "bits": bits, "worlds": worlds}


def decide(p, rates):
    p = np.asarray(p, dtype=float)
    if (
        p.shape != (12, 4)
        or rates.shape != (5, 7, 7)
        or not ((p >= 0) & (p <= 1)).all()
        or not ((rates >= 0) & (rates <= 1)).all()
    ):
        raise ValueError("Expected one forecast for each tool and request")
    strength = (2 * p - 1) ** 2
    index = strength.argmax(-1)
    one = np.arange(4) == index[:, None]
    reuse = np.where(one, 1.0, rates[..., None, None])
    gain = Q * (1 - Q) * (reuse**2 * strength).sum(-1)
    buy = gain > PRICE
    buy[:, 0] = False
    a = reuse * buy[..., None]
    q = Q + a[..., None, :] * (np.arange(2)[:, None] - Q)
    forecast = q + (1 - 2 * q) * p[:, None, :]
    return {"index": index, "gain": gain, "buy": buy, "forecast": forecast}


def report():
    raw = grid()
    # Oracle conditional means computed by summing exact joint probabilities.
    for f in range(4):
        for b in (0, 1):
            mask = raw["bits"][:, f] == b
            w = raw["worlds"][:, mask]
            cond = w @ raw["bits"][mask] / w.sum(axis=1, keepdims=True)
            target = Q + raw["rho"][:, None] * (b - Q)
            target = np.where(np.arange(4) == f, float(b), target)
            np.testing.assert_allclose(cond, target, atol=1e-14, rtol=0)
    return {
        "run": 5878,
        "registration": REG,
        "rules": RULES,
        "axes": "rates = true scope, policy, disagreement count. mass = count given scope. worlds = pattern given scope. oracle alone reads true scope.",
    }, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
