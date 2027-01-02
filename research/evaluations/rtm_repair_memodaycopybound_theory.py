"""R9468. Exhaustive risk on the fixed budget adaptive tree."""

from itertools import product
from math import comb

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodaycopyprior_audit import _masses
from rtm_repair_memodaytwincache_audit import _choose

REG = "4f13b1544534322603e8012dceb598002473d313"
NAMES = ["theory", "data", "measure", "policy", "score", "verify"]


def file(n, label):
    if n not in range(9468, 9474) or label != NAMES[n - 9468]:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycopybound-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9468]), PINS[n])


def words(bits):
    state = [""] * 8
    for bit in bits:
        idx = _choose(4, tuple(state))
        state[idx] += bit
    return tuple(state)


def law(paths, rho8):
    joint = []
    for row in paths:
        # A shared replica cannot produce a discordant pair. Its entire
        # transcript has zero joint mass and no conditional needs evaluation.
        if rho8 == 8 and any(w in ("01", "10") for w in row):
            joint.append([0.0] * 10)
            continue
        repeats = sum(len(w) == 2 for w in row)
        scale = 2 * 32**17 * 8**repeats
        joint.append([v / scale for v in _masses(row, rho8)])
    out = np.asarray(joint)
    if abs(out[:, 0].sum() - 1) > 1e-12:
        raise ArithmeticError("Invalid observation masses")
    return out


def basis(rho):
    return np.array([comb(4, i) * rho**i * (1 - rho) ** (4 - i) for i in range(5)])


def historical(k):
    p = (8 - k) * 271 / 8192
    return np.array([comb(32, d) * p**d * (1 - p) ** (32 - d) for d in range(33)])


def choose(grid):
    low, high = grid[1], grid[7]
    h0, h1 = historical(1), historical(7)
    den = h0 + h1
    older = h1 / den
    weight = np.arange(33) / 64
    t = 0.5 + (older[:, None] - 0.5) * weight[None]

    def mix(prob):
        return low + (high - low) * prob[..., None, None]

    post = mix(t)
    vote = post[..., 1:] / post[..., :1]
    multiplicity = np.array([1] * 8 + [24]) / 32

    # Last slot collects 24 exchangeable sites beyond the first eight.
    def loss(joint):
        err = vote**2 * joint[..., :1] + (1 - 2 * vote) * joint[..., 1:]
        return (err @ multiplicity).sum(-1)

    # 3:1 persistence/reversal implies true conditional high-copy
    # probability .25+.5*Pr(previous high | past), not the model's choice.
    expected = (den / 2) @ loss(mix(0.25 + 0.5 * older)[:, None])
    levels = np.arange(0, 9, 2)
    risks = np.stack([(den / 2) @ loss(grid[i]) for i in levels], axis=1)
    coeff = np.linalg.solve(
        np.stack([basis(i / 8) for i in levels]), (risks - risks[:1]).T
    ).T
    step = np.argmin(np.where(coeff.max(1) <= 0.00075, expected, np.inf))
    return {
        "step": np.asarray(step),
        "expected": expected,
        "bernstein": coeff,
        "risk": risks,
        "historical": older,
    }


def report():
    paths = [words(bits) for bits in product("01", repeat=8)]
    grid = {k: law(paths, k) for k in (0, 1, 2, 4, 6, 7, 8)}
    return {
        "run": 9468,
        "registration": REG,
        "sources": [PINS[9466], PINS[9467]],
        "layout": "History coefficient = step over 64. Expected Brier with 3:1 stable and reversed. Fixed-rate risks at quarters. Degree-four Bernstein coefficients bound excess over ignoring past copying.",
    }, choose(grid)


if __name__ == "__main__":
    io.save(file(9468, "theory"), *report())
