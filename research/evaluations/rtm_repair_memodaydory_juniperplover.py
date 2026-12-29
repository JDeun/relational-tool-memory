"""Causal probe allocation by a learned mixture of transition operators."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_pearlcoot as fit
from rtm_repair_memodaydory_rimeheron import Tool, answer, bits

SEEDS = range(150501001, 150501005)
MIX = (0.50, 0.25, 0.25)
STICK = (1.0, 0.0, 0.0)


class Plan(NamedTuple):
    gain: tuple
    read: np.ndarray
    latest: np.ndarray


class Entry(NamedTuple):
    a: np.ndarray
    b: np.ndarray
    selected: np.ndarray
    reply: np.ndarray
    digit: np.ndarray


def emission(p):
    # Three observation-only symbols, then 00 or 11 with B' equal to B, then with B' equal to S.
    rate = np.array(p[:2])
    L = np.array(
        [
            104.0,
            88.0,
            0.0,
            104 * p.error,
            88 * p.error,
            104 * (1 - p.error),
            88 * (1 - p.error),
        ]
    )
    T = np.array(
        [
            59.0,
            43.0,
            45.0,
            59 * (1 - p.error),
            43 * (1 - p.error),
            59 * p.error,
            43 * p.error,
        ]
    )
    return L[:, None] * rate + T[:, None] * (1 - rate)


def kernel(p):
    ds = np.array([p.delta, 0.5, 1 - p.delta])
    trans = np.stack([1 - ds, ds], axis=1)
    mat = np.stack([trans, trans[:, ::-1]], axis=1)
    return emission(p)[:, None, :, None] * mat


def collapse(state, p):
    return np.sum(state * np.array(p[:2]), axis=(-2, -1))


def transition(state, digit, k):
    post = state[..., None] * k[digit]
    out = post.sum(axis=-2)
    den = out.sum(axis=(-2, -1))
    return out / den[..., None, None], den


def compile_bank(p, weights=MIX, length=fit.STEPS):
    if not 1 <= length <= 6:
        raise ValueError("prefix depth")
    k = kernel(p)
    state = np.repeat(np.array(weights)[None, :, None] / 2, 2, axis=2)
    gains = []
    for i in range(length):
        # Each column is one action-independent prefix. An active disagreement
        # cannot be a copy, so the response cancels from the posterior.
        beliefs = []
        mass = []
        means = []
        for d in range(7):
            x, z = transition(state, d, k)
            mass.append(z)
            means.append(collapse(x, p))
            if i + 1 < length:
                beliefs.append(x)
        group = []
        for u in (0, 1):
            a, b = 3 + u, 5 + u
            np.testing.assert_allclose(mass[a] + mass[b], mass[u], rtol=1.0e-13)
            group.append(mass[a] * mass[b] / mass[u] ** 2 * (means[a] - means[b]) ** 2)
        gains.append(np.stack([*group, np.zeros_like(group[0])], axis=-1))
        if i == 0:
            latest = np.stack(means, axis=1).ravel()
        if i + 1 < length:
            state = np.stack(beliefs, axis=1).reshape(-1, 3, 2)
    return Plan(tuple(gains), np.stack(means, axis=1).ravel(), latest)


def symbol(a, b):
    return np.where(a == b, a, 2).astype(np.int32)


def choose(gain, index, obs, coin, mode):
    if mode == "random":
        return coin.astype(np.intp)
    if mode == "agree":
        u = (obs != 2).astype(int)
    else:
        u = gain[index, obs]
        if mode == "reverse":
            u = -u
        elif mode != "best":
            raise ValueError(mode)
    diff = u[:, 1] - u[:, 0]
    return np.where(np.abs(diff) <= 1.0e-14, coin, diff > 0).astype(np.intp)


def step(t, i, which, edit=False):
    a, b = t.read(i)
    ix = np.arange(len(a)), which
    chosen = b[ix]
    r = t.do(i, ~chosen, which)
    if edit and i == 0:
        r = ~r
    digit = symbol(a, b)
    digit[ix] += np.where(digit[ix] == 2, 0, 3 + 2 * (r != chosen))
    return Entry(a, b, which, r, digit)


def execute(t, plan, mode="best", fixed=None, edit=False):
    n = len(t.coins[0])
    index = np.zeros((n, 2), dtype=np.int32)
    log = []
    for i, gain in enumerate(plan.gain):
        obs = symbol(*t.read(i))
        which = (
            choose(gain, index, obs, t.coins[i][:, 0], mode)
            if fixed is None
            else fixed[i].selected
        )
        entry = step(t, i, which, edit)
        index = index * 7 + entry.digit
        log.append(entry)
    return tuple(log), index


def address(log, ignore=False):
    x = 0
    for row in log:
        x = x * 7 + (symbol(row.a, row.b) if ignore else row.digit)
    return x


def direct(log, p, weights=MIX):
    # No use of prefix digits or precompiled operators. Reconstruct both branches from the log.
    mass = np.broadcast_to(
        np.array(weights)[:, None] * np.array([0.5, 0.5]), (*log[0].a.shape, 3, 2)
    ).copy()
    d = np.array([p.delta, 0.5, 1 - p.delta])
    for a, b, which, v, _ in log:
        L = (104.0 - 16 * a) * (a == b)
        T = np.where(a != b, 45.0, 59.0 - 16 * a)
        idx = np.arange(len(a)), which
        L[idx] *= np.where(v != b[idx], 1 - p.error, p.error)
        T[idx] *= np.where(v == b[idx], 1 - p.error, p.error)
        r0 = mass[..., 0] * (p.low * L + (1 - p.low) * T)[..., None]
        r1 = mass[..., 1] * (p.high * L + (1 - p.high) * T)[..., None]
        total = (r0 + r1).sum(axis=-1, keepdims=True)
        mass[..., 0] = ((1 - d) * r0 + d * r1) / total
        mass[..., 1] = ((1 - d) * r1 + d * r0) / total
    return mass[..., 0].sum(axis=-1) * p.low + mass[..., 1].sum(axis=-1) * p.high


def changes(a, b):
    return sum(int(np.sum(x.selected != y.selected)) for x, y in zip(a, b))


def restore(t, plan, p, n=128):
    import copy

    small = copy.copy(t)
    for key in ("_noise", "_c", "coins"):
        setattr(small, key, [x[:n] for x in getattr(t, key)])
    small.observed = [tuple(x[:n] for x in pair) for pair in t.observed]
    small.calls = 0
    raw, i = execute(small, plan)
    fixed, j = execute(small, plan, fixed=raw, edit=True)
    revised, k = execute(small, plan, edit=True)
    x, y = small.read(fit.STEPS)
    scores = lambda z: bits(answer(plan.read[z], x, y))
    for hist, ind in ((raw, i), (fixed, j), (revised, k)):
        np.testing.assert_array_equal(address(hist), ind)
        np.testing.assert_allclose(
            plan.read[ind], direct(hist, p), rtol=0, atol=2.0e-13
        )
    for ed, expected, log in ((False, i, raw), (True, k, revised)):
        again, r = execute(small, plan, edit=ed)
        assert changes(log, again) == 0
        np.testing.assert_array_equal(expected, r)
        np.testing.assert_array_equal(scores(expected), scores(r))
        for a, b in zip(log, again):
            np.testing.assert_array_equal(a.reply, b.reply)
    return [
        changes(raw, revised),
        int((i != j).sum()),
        int((i != k).sum()),
        int((scores(i) != scores(j)).sum()),
        int((scores(i) != scores(k)).sum()),
    ]


def trial(seed, case, p, bank, single, n=fit.SIZE):
    t = Tool(np.random.default_rng(seed), (n, 2), case, fit.STEPS)
    log, index = execute(t, bank)
    np.testing.assert_array_equal(address(log), index)
    q = bank.read[index]
    pi = {
        "memory": q,
        "external": direct(log, p),
        "persistent": single.read[index],
        "constant": 0.5,
        "removed": sum(p[:2]) / 2,
        "inverted": p.high + p.low - q,
        "oracle": direct(log, case, STICK),
        "ignored": bank.read[address(log, True)],
        "last": bank.latest[log[-1].digit],
    }
    np.testing.assert_allclose(pi["external"], q, rtol=0, atol=2.0e-13)
    requests = {}
    for mode in ["random", "agree", "reverse", "stick"]:
        hist, z = execute(
            t, single if mode == "stick" else bank, "best" if mode == "stick" else mode
        )
        requests[mode] = changes(log, hist)
        pi[mode] = bank.read[z]
        if mode == "stick":
            pi["both_fixed"] = single.read[z]
    test = t.read(fit.STEPS)
    scores = {name: answer(v, *test) for name, v in pi.items()}
    assert all(np.isfinite(z).all() for z in scores.values())
    np.testing.assert_array_equal(bits(scores["memory"]), bits(scores["external"]))
    assert t.calls == 5 * n * fit.STEPS
    truth = t.truth[fit.STEPS]
    good = bits(scores["memory"]) == truth
    groups = fit.strata(t)
    results = {k: fit.evaluate(v, truth, good, groups) for k, v in scores.items()}
    return {
        "scores": results,
        "edit": restore(t, bank, p),
        "requests": requests,
        "calls": t.calls,
        "ports": [int(t.swap), *map(int, t.flip)],
    }


def study(seeds):
    data = []
    for s in seeds:
        p = fit.fit(s).dynamics
        bank = compile_bank(p)
        single = compile_bank(p, STICK)
        data.append(
            {
                "parameters": p,
                "rows": [
                    trial(s + 100 * j, case, p, bank, single)
                    for j, case in enumerate(fit.CASES)
                ],
            }
        )
    return data


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
