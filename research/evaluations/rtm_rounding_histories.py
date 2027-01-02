"""Frozen R5772 history generator. Only completed responses leave the blind split."""

import numpy as np
import rtm_rounding_objective as base

RATES = np.array([0.5, 0.9, 0.99])
T = np.full((3, 3), 0.025)
np.fill_diagonal(T, 0.95)
FAMILIES = ("stable", "abrupt", "gradual", "return")
N = 512


def signatures():
    archive = base.pred.locked(base.dev.DEST, base.pred.BASE)
    codes = archive["bits"][:, archive["fixed"]].astype(np.uint8)
    if len(np.unique(codes, axis=0)) != 8:
        raise ValueError("Ambiguous setting")
    return codes


def development(rng, n):
    z = rng.integers(3, size=n)
    path = [z]
    for _ in range(32):
        change = rng.random(n) < 0.05
        z = (z + change * rng.integers(1, 3, size=n)) % 3
        path.append(z)
    return RATES[np.stack(path, axis=1)]


def schedule(rng, n):
    time = np.arange(33)[None, :]
    stable = np.repeat(rng.choice(RATES, (n, 1)), 33, axis=1)

    def ramp(fraction):
        rising = rng.integers(2, size=(n, 1))
        return 0.50 + 0.49 * np.where(rising, fraction, 1 - fraction)

    abrupt = ramp(time >= rng.integers(17, 32, size=(n, 1)))
    gradual = ramp(time / 32)
    transient = ramp((time >= 8) & (time < rng.integers(25, 32, size=(n, 1))))
    return np.concatenate([stable, abrupt, gradual, transient])


def observe(rng, rates, codes):
    old = rng.integers(8, size=rates.shape)
    same = rng.random(rates.shape) < rates
    current = (old + (~same) * rng.integers(1, 8, size=rates.shape)) % 8
    return np.concatenate(
        [codes[old], codes[current], same[..., None]], axis=-1
    ).astype(np.uint8)


def training():
    rng = np.random.default_rng(577201)
    data = observe(rng, development(rng, 8192), signatures())
    return data[:, :32].copy(), data[:, 32, -1].copy()


def blind():
    rng = np.random.default_rng(577202)
    # No outcome at time 32 is drawn, and no schedule is returned.
    return observe(rng, schedule(rng, N)[:, :32], signatures())


def revision(x):
    codes = signatures()
    ledger = x.copy()
    old = ledger[:, -1, :4]
    pos = (old[:, None] == codes).all(-1)
    if not (pos.sum(1) == 1).all():
        raise ValueError("Unknown previous signature")
    original = ledger[:, -1].copy()
    alternate = (pos.argmax(1) + original[:, -1]) % 8
    ledger[:, -1, 4:8] = codes[alternate]
    ledger[:, -1, 8] ^= 1
    damaged = ledger.copy()
    ledger[:, -1] = original
    return damaged, ledger


def permutation(n):
    rng = np.random.default_rng(577203)
    return np.stack([rng.permutation(32) for _ in range(n)])


def direct(x):
    same = x[:, :, -1].astype(float)
    result = [np.full(len(x), p) for p in RATES]
    result.extend(
        (same[:, -window:].sum(1) + 1) / (window + 2) for window in (4, 8, 16, 32)
    )
    belief = np.full((len(x), 3), 1 / 3)
    for match in same.T:
        belief *= np.where(match[:, None], RATES, 1 - RATES)
        belief = belief / belief.sum(-1, keepdims=True) @ T
    return np.stack([*result, belief @ RATES])


def policy_cost():
    # Do not read R5770 targets. Rebuild both predictions and labels from development.
    raw = base.plan_all()
    bits = base.pred.locked(base.dev.DEST, base.pred.BASE)["bits"]
    old, current = raw["pairs"].T
    target = bits[current][:, [base.pred.equivalent(*s) for s in base.pred.SPEC]]
    cost = ((raw["forecast"][:, 1] - target) ** 2).mean(-1)
    cost += (raw["queries"][:, 1] >= 0).sum(-1) * float(base.dev.FEE)
    return np.stack(
        [cost[:, old == current].mean(-1), cost[:, old != current].mean(-1)]
    )


def select(p, cost):
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Invalid probability")
    return np.argmin(p[..., None] * cost[0] + (1 - p[..., None]) * cost[1], axis=-1)
