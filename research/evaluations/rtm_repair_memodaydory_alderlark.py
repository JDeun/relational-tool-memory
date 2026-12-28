"""Hold the restart horizon fixed while changing granularity and family mass."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_lemonjay as gen

SEEDS = range(108701001, 108701007)
GRID = list(product((0.0, 0.25, 0.5, 0.8), (0.0, 0.5, 1.0)))


def reset(w, k):
    return np.diag(w[:k] / w[:k].sum())


def shift(state, pair):
    h, r = pair
    mass = state.sum(1)
    return (1 - h) * state + h * (
        (1 - r) * mass[:, None] / len(mass) + r * np.diag(mass)
    )


def prior(state, like, pair):
    start = shift(state, pair)
    prod = np.cumprod(16 * like[:, : len(state)], axis=0)
    pred = np.vstack([np.ones(len(state)), prod[:-1]]) * start.sum(0)
    pred /= pred.sum(1, keepdims=True)
    return np.pad(pred, ((0, 0), (0, 35 - len(state))))


def update(state, like, pair):
    start = shift(state, pair)
    end = start * np.prod(16 * like[:, : len(state)], axis=0)
    evidence = end.sum()
    return end / evidence, float(-np.log(evidence))


def sample(net, k, wires, rng, paths):
    result = []
    for u, v in paths:
        log, g = gen.history(rng, wires, u)
        w = gen.prior(net, k, log, g)
        likes = []
        cut = rng.integers(1, 16)
        for stage in (u, v, np.where(np.arange(16) < cut, v, u), u):
            dev, obs = gen.draw(rng, 16, wires, stage)
            e = gen.start(rng, dev)
            rec = gen.z.execute(dev, e, e.j)
            likes.append(gen.evidence(net, k, rec, obs))
        result.append((w, likes))
    return result


def loss(series, k, pair):
    score = 0.0
    for w, rows in series:
        state = reset(w, k)
        for like in rows:
            state, nll = update(state, like, pair)
            score += nll
    return float(score / (64 * len(series)))


def paths(rng):
    available = [
        p for p in product(range(35), repeat=2) if p[0] != p[1] and p not in gen.PATHS
    ]
    return [available[i] for i in rng.choice(len(available), 24, replace=False)]


def train(net, k, wires, rng):
    s = sample(net, k, wires, rng, paths(rng))

    def fit(n):
        return GRID[np.argmin(np.array([loss(s, n, p) for p in GRID]).round(13))]

    return {"pair": fit(35), "single": fit(22)}


def calibrate(system, rng):
    return train(system[3], system[5], system[6], rng)


FAMILY = np.r_[np.full(22, 1 / 66), 1 / 3, np.full(12, 1 / 36)]
UNIFORM = np.full(35, 1 / 35)


def rule(pair, device):
    h, r = pair
    return (1 - (1 - h) ** (1 / 16) if device else h), r


def predict(state, h, r, w):
    p = state.sum(1)
    return (1 - h) * state + h * ((1 - r) * p[:, None] * w + r * np.diag(p))


def scan(state, like, pair, device=True, family=True):
    w = FAMILY if family else UNIFORM
    h, r = rule(pair, device)
    rows = []
    loss = 0.0
    for i, v in enumerate(like):
        if i == 0 or device:
            state = predict(state, h, r, w)
        rows.append(state.sum(0))
        joined = state * (16 * v)
        norm = joined.sum()
        state = joined / norm
        loss -= np.log(norm)
    return np.array(rows), state, float(loss)


def check(state, pair, w):
    x = state
    for _ in range(16):
        x = predict(x, *rule(pair, True), w)
    return float(abs(x - predict(state, *pair, w)).max())


def evaluate(seq, pair, device, family):
    errors = []
    scores = []
    groups = []
    for p, blocks in seq:
        state = reset(p, 35)
        errors.append(check(state, pair, FAMILY if family else UNIFORM))
        trace = []
        for obs in blocks:
            prev = state
            marginal, state, nll = scan(state, obs, pair, device, family)
            assert abs(nll + np.log((marginal * obs * 16).sum(1)).sum()) < 1e-10
            if not device and not family:
                ref, value = update(prev, obs, pair)
                errors.extend([float(abs(state - ref).max()), abs(value - nll)])
            scores.append(nll)
            current = state.sum(0)
            trace.append([float(current[22]), float(current[23:].sum())])
        groups.append(trace)
    assert max(errors) < 1e-10
    return {"loss": sum(scores) / 768, "error": max(errors), "mass": groups}


def trial(seed):
    rng = np.random.default_rng(seed)
    net, rho = gen.train(rng)
    k, wires = gen.f.kernel(rho), gen.links(rng)
    params = train(net, k, wires, rng)
    test = sample(net, k, wires, rng, gen.PATHS)
    return {
        "params": params,
        "cells": [
            evaluate(test, params["pair"], i, j)
            for i, j in product((False, True), repeat=2)
        ],
    }


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
