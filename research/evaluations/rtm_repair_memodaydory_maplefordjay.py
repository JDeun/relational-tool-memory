"""Discover a transfer trigger from historical responses with a perfect proxy."""

import json
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_brightfirwren as shift
import rtm_repair_memodaydory_pineduskfinch as m
import rtm_repair_memodaydory_rainbirchlark as isolated
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(196101001, 196101005)


def stream(seed, j):
    return np.random.default_rng(np.random.SeedSequence(seed + 31000).spawn(12)[j])


def simulator(seed, k, history, env="stable"):
    R, law = m.observed(seed + (6000 if history else 12000), k, 32, 0.19)
    rng = np.random.default_rng(seed + (10000 if history else 19000))
    key, shadow = stream(seed, 1).choice(6, 2, replace=False)
    flags = rng.choice([False, True], size=(*R.shape[:2], 6))
    if history:
        flags[..., shadow] = flags[..., key]
    ix = (-law).argsort(axis=2)[..., :2]
    swap = law.copy()
    np.put_along_axis(swap, ix, np.take_along_axis(law, ix[..., ::-1], axis=2), axis=2)

    def machine(bits, noise):
        switch = bits[..., key] ^ (noise < 0.08)
        if env == "constant":
            switch = np.zeros_like(switch)
        if env == "reversed" and not history:
            switch = ~switch
        return np.where(switch[..., None], swap, law)

    now = machine(flags, rng.random(flags.shape[:2]))
    if not history:
        return R, flags, now
    draw = stream(seed, 0)
    freq = (
        np.stack(
            [draw.multinomial(256, p) for p in now.reshape(-1, R.shape[-1])]
        ).reshape(R.shape)
        / 256.0
    )
    return R, flags, freq, machine


def regression(R, flag, Y):
    x = m.features(R)

    def solve(mask):
        z = x[mask].reshape(-1, 4)
        return np.linalg.solve(z.T @ z + np.eye(4), z.T @ (Y - R)[mask].ravel())

    return solve(~flag), solve(flag), solve(np.ones_like(flag))


def candidates(R, F, Y):
    fits = [regression(R, col, Y) for col in F.transpose(2, 0, 1)]
    loss = np.array(
        [
            np.square(Y - shift.predict(R, F[..., j], p)).sum()
            for j, p in enumerate(fits)
        ]
    )
    return fits, np.flatnonzero(loss <= loss.min() + 1.0e-12)


def passive(seed, R, F, Y, machine):
    fits, ids = candidates(R, F, Y)
    return ids[0], fits[ids[0]], {"discovery": [int(len(ids) > 1), len(ids)]}


def assemble(seed, k, method, env="stable"):
    old = simulator(seed, k, True, env)
    j, params, info = method(seed, *old)
    R, F, law = simulator(seed, k, False, env)
    S = shift.predict(R, F[..., j], params)
    return (
        S,
        law,
        {
            "plain": R,
            "pooled": m.layer(R, params[2]),
            "swapped": shift.predict(R, ~F[..., j], params),
        },
    ), info


def experiment(seed, k, trained, n, method, env="stable"):
    log = {}

    def build(z, i):
        bundle, info = assemble(z, i, method, env)
        log.update(info)
        return bundle

    with patch.object(m.initial_policy.base, "table", isolated.first):
        return m.trial(seed, k, trained, n, builder=build, diagnostic=lambda *args: log)


def trial(seed, k, trained, n=256):
    return experiment(seed, k, trained, n, passive)


def batch(seed):
    trained = a.c.fit(seed)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
