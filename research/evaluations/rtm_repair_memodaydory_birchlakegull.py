"""Decide before the next counterfactual response, then use it for prediction."""

import json

import numpy as np
import rtm_repair_memodaydory_aspencragtern as x
from rtm_repair_memodaydory_aspencragtern import GRID, a, b, f, h, u

SEEDS = range(260301001, 260301005)
ARMS = (*h.BASE, "full", "lag", "short", "three", "fixed", "erased")


def first(st, signs, ch, lag=False):
    states = np.stack([u.step(st, ev, [*signs, i]) for i in (0, 1) for ev in ch])
    if lag:
        ml = states.sum((1, 3), keepdims=True)
        states = states.sum(-1, keepdims=True) * ml / ml.sum(-1, keepdims=True)
    return states


def joint(states, signs):
    early, once, repeat = states.transpose(1, 0, 2, 3, 4)
    move = early * u.hazard(len(signs) + 2)
    # Sum over phase after, not before, the second switch.
    marginal = (
        early - move + move[:, :, ::-1] + once + 0.6 * repeat + 0.4 * repeat[:, :, ::-1]
    )
    rate = np.array(
        [[u.rates([*signs, s, t])[:, :, 0] for t in (0, 1)] for s in (0, 1)]
    )
    flipped = np.einsum(
        "sylom,stlo->sytm", marginal.reshape(2, 2, 3, 2, 2), rate
    ).reshape(4, 2, 2)
    r = states.sum((1, 2, 3))
    q = flipped.copy()
    q[:, :, 1] = r[:, None, 1] - q[:, :, 1]
    return r, q


def expand(states, signs):
    r = states.sum((1, 2, 3))
    q = np.zeros((4, 2, 2))
    for i, st in enumerate(states):
        for t in range(2):
            for m in range(2):
                nxt = u.step(st, np.eye(2)[m], [*signs, i // 2, t])
                q[i, t, m] = r[i, m] * u.mode(nxt)[1]
    return r, q


def backup(r, q, channels, curve):
    # axes: current action/reply, next direction, training context, next reply
    w = r @ channels.reshape(-1, 2).T
    top = q @ channels.reshape(-1, 2).T
    mass = w[:, None, :]
    values = (mass * np.interp(top / mass, GRID, curve)).reshape(
        len(r), 2, len(channels), 2
    )
    action = values.sum(3)
    adaptive = action.max(1).mean(1)
    fixed = action.mean(2).max(1)
    random = action.mean((1, 2))
    peek = values.max(1).sum(2).mean(1)
    erase = np.interp(q.sum(2).mean(1), GRID, curve)
    assert np.all(peek >= adaptive - 1e-12) and np.all(adaptive >= fixed - 1e-12)
    assert np.all(fixed >= random - 1e-12) and np.all(random >= erase - 1e-12)
    return np.stack([adaptive, random, fixed, erase, peek])


def scores(st, signs, pack, ch, lag=False, explicit=False):
    curve, _, channels = pack
    states = first(st, signs, ch, lag)
    mass = ch @ u.mode(st)
    r, q = (expand if explicit else joint)(states, signs)
    base = np.interp(r[:, 1], GRID, curve)
    return (base + backup(r, q, channels, curve)).reshape(5, 2, 2) @ mass


def choose(st, signs, pack, tabs, bits, pool, method):
    note = {
        "live": 0,
        "adapt": 0,
        "pre": 0,
        "over": 0,
        "peekflip": 0,
        "switched": 0,
        "early": 0,
        "blind": 0,
    }
    if method == "short" or len(signs) >= 22:
        return b.myopic(st, signs, pack[0], tabs, bits, pool)[0], note
    if method == "three":
        return x.prev.choose(st, signs, pack[0], tabs, bits, pool, "retain")
    values = scores(st, signs, pack, tabs[0].sum(2), method == "lag", method == "full")[
        :, list(bits[:2])
    ]
    choice = f.rank(values[{"analytic": 1, "fixed": 2, "erased": 3}.get(method, 0)])
    if method == "memory":
        legal, uniform, fixed, blind, peek = values
        note.update(
            live=1,
            adapt=round(1e9 * (legal.max() - uniform.max())),
            pre=round(1e9 * (legal.max() - fixed.max())),
            over=round(1e9 * (peek.max() - legal.max())),
            peekflip=int(choice != f.rank(peek)),
            switched=int(choice != f.rank(uniform)),
            early=int(choice != f.rank(fixed)),
            blind=int(choice != f.rank(blind)),
        )
    return choice, note


def batch(seed):
    params = x.fit(seed)
    return [x.compare(seed, k, *params, ARMS, choose, "full") for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
