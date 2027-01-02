"""Test reliance on a potentially unrelated instrument."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_maplefordjay as c
import rtm_repair_memodaydory_pineduskfinch as m
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(198501001, 198501005)


def stream(seed, j):
    return np.random.default_rng(np.random.SeedSequence(seed + 31000).spawn(32)[j])


def wiring(seed):
    return stream(seed, 1).choice(6, 2, replace=False)


def change(flags, key, shadow, mode):
    if mode == 0:
        return flags[..., key]
    if mode == 1:
        return ~flags[..., key]
    if mode == 2:
        return np.zeros(flags.shape[:-1], dtype=bool)
    if mode == 3:
        return flags[..., shadow]
    if mode == 4:
        return flags[..., key] ^ flags[..., shadow]
    raise ValueError(mode)


def swap(law):
    idx = np.argsort(-law, axis=2)[..., :2]
    other = law.copy()
    np.put_along_axis(
        other, idx, np.take_along_axis(law, idx[..., ::-1], axis=2), axis=2
    )
    return other


def experience(seed, k, copy_rate=0.84):
    key, shadow = wiring(seed)
    R, law = m.observed(seed + 6000, k, 32, 0.16)
    rng = np.random.default_rng(seed + 10000)
    F = rng.choice([False, True], size=(*R.shape[:2], 6))
    F[..., shadow] = np.where(
        rng.random(F.shape[:2]) < copy_rate, F[..., key], F[..., shadow]
    )
    trigger = F[..., key] ^ (rng.random(F.shape[:2]) < 0.06)
    P = np.where(trigger[..., None], swap(law), law)
    draw = stream(seed, 0)
    Y = (
        np.stack(
            [draw.multinomial(256, p) for p in P.reshape(-1, P.shape[-1])]
        ).reshape(P.shape)
        / 256.0
    )
    fits, ids = c.candidates(R, F, Y)
    return int(ids[0]), fits[ids[0]]


def mode_for(seed):
    return (seed - 1) % 4


def world(seed, k, mode=None):
    key, shadow = wiring(seed)
    if mode is None:
        mode = mode_for(seed)
    rng = np.random.default_rng(seed + 19000)
    R, law = m.observed(seed + 12000, k, 32, 0.16)
    F = rng.choice([False, True], size=(*R.shape[:2], 6))
    active = change(F, key, shadow, mode) ^ (rng.random(F.shape[:2]) < 0.06)
    if mode == 2:
        active[:] = False
    other = swap(law)
    test = np.where(active[..., None], other, law)
    # Only the simulator knows the current mechanism and whether the reference transfers.
    env = stream(seed, 2)
    ref = mode if env.random() < 0.5 else (mode + int(env.integers(1, 4))) % 4

    def port(target, arm):
        fault = stream(seed, 3 + arm * 2)
        draw = stream(seed, 4 + arm * 2)
        situation = mode if target else ref

        def ask(bits, row):
            flip = change(bits, key, shadow, situation) ^ (
                fault.random(len(bits)) < 0.06
            )
            if situation == 2:
                flip[:] = False
            u = draw.random(len(bits))
            if not target:
                return np.where(
                    u < np.where(flip, 0.16, 0.69), 1, np.where(u < 0.85, -1, 0)
                )
            cols = R.shape[2]
            P = np.where(
                flip[:, None], other.reshape(-1, cols)[row], law.reshape(-1, cols)[row]
            )
            label = (P.cumsum(1) < u[:, None]).sum(1)
            rank = np.argsort(-R.reshape(-1, cols), axis=1, kind="stable")[row, :2]
            return (label == rank[:, 0]).astype(int) - (label == rank[:, 1]).astype(int)

        return ask

    return R, F, test, port


def rows(R):
    freq = np.sort(R.reshape(-1, R.shape[-1]), axis=1)
    return np.argsort(freq[:, -2] - freq[:, -1], kind="stable")[:8]


def fixed(seed, R, port, target=False, arm=0, n=32):
    rng = stream(seed, 16 + arm)
    ask = port(target, arm)
    take = rows(R)
    scores = []
    for j in range(6):
        lo = rng.choice([False, True], size=(n, 6))
        hi = lo.copy()
        lo[:, j], hi[:, j] = False, True
        row = rng.choice(take, n)
        scores.append(float((ask(lo, row) - ask(hi, row)).mean() * 0.5))
    return np.array(scores)


def largest(scores, cut=0.2):
    j = int(abs(scores).argmax())
    return None if abs(scores[j]) <= cut else (j, bool(scores[j] < 0))


def tables(R, F, history, choice):
    j, p = history
    old = c.shift.predict(R, F[..., j], p)
    pool = m.layer(R, p[2])
    selected = (
        R if choice is None else c.shift.predict(R, F[..., choice[0]] ^ choice[1], p)
    )
    return selected, {"plain": R, "pooled": pool, "observed": old}


def reference(seed, k):
    history = experience(seed, k)
    R, F, law, port = world(seed, k)
    pick = largest(fixed(seed, R, port))
    S, other = tables(R, F, history, pick)
    return (S, law, other), {
        "probe": [384, 0, int(pick is None), int(pick is not None and pick[1])]
    }


def run(seed, k, trained, n, prepare):
    log = {}

    def build(z, i):
        pack, data = prepare(z, i)
        log.update(data)
        return pack

    with patch.object(m.initial_policy.base, "table", c.isolated.first):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=lambda *args: log)


def trial(seed, k, trained, n=256):
    return run(seed, k, trained, n, reference)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
