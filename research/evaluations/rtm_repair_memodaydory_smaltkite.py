"""Separate sign and mechanism times in the prior over pre-probe states."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_pearlskua as c

a, h, m = c.a, c.h, c.m
SEEDS = range(79501001, 79501009)
ROWS = np.array(
    [
        (i, ss, kk, offset, k, b)
        for i, (ss, kk) in enumerate((*c.TIMES, (0, 0)))
        for offset in ((1, 2) if kk else (0,))
        for k in range(3)
        for b in range(16)
    ]
)
MODE, SS, KK, OFFSET, K, BITS = ROWS.T
TYPE = (MODE[:, None] == np.arange(10)) * 1.0
SIGN = a.SIGN[BITS]


def law(t):
    mech = (K + ((KK > 0) & (t >= KK)) * OFFSET) % 3
    sign = SIGN * np.where((SS > 0) & (t >= SS), -1, 1)[:, None]
    meter = np.where((MODE == 9) & (t >= 6), -1, 1)
    force = np.stack([meter * (mech == k) for k in (0, 1)], 1)
    emit = np.column_stack((np.ones(len(mech)), force))
    effect = np.column_stack(
        (np.ones(len(mech)), 2 * (mech == 0) - 1, 2 * (mech == 1) - 1)
    )
    return sign[:, :, None] * emit[:, None], sign[:, :, None] * effect[:, None]


RAW = np.stack([law(t)[0] for t in range(1, 8)], 1)


class Model(NamedTuple):
    prior: np.ndarray
    emit: np.ndarray
    probe: np.ndarray
    target: np.ndarray
    strength: np.ndarray


def model(prior, rate):
    coef = np.array([rate[0], rate[1], rate[1]])
    prob = prior[BITS] / (3 * np.where(KK == 0, 1, 2) * 10)
    return Model(
        prob,
        RAW * coef,
        (law(8)[0][:, :, 1:] * rate[1]).reshape(len(K), 8),
        law(9)[1].reshape(len(K), 12) * rate[0],
        np.array(rate),
    )


def norm(q):
    return q / q.sum(1, keepdims=True)


def posterior(x, model):
    f = model.emit.reshape(len(K), -1)
    v = x.reshape(len(x), -1)
    ll = (v > 0).astype(float) @ np.log1p(f).T + (v < 0).astype(float) @ np.log1p(-f).T
    return norm(model.prior * np.exp(ll - ll.max(1, keepdims=True)))


def restrict(s, choice):
    keys = {"tied": [0, 4, 8], "free": range(9), "all": range(10)}
    return norm(s * np.isin(MODE, list(keys[choice])))


def train(rng):
    dev = c.draw(rng, 512)
    x = m.evidence(h.record(dev.w, cut=7))[:, :7]
    cnt = x.sum(1).reshape(len(x), -1)
    count = abs(x).sum(1).reshape(len(x), -1)
    first = RAW[:48, 0].reshape(48, -1)
    prior = np.ones(16) / 16
    rate = np.array([0.5, 0.4])
    for _ in range(8):
        coef = first * np.tile([rate[0], rate[1], rate[1]], 4)
        ll = ((count + cnt) @ np.log1p(coef).T + (count - cnt) @ np.log1p(-coef).T) / 2
        w = norm(np.exp(ll) * np.tile(prior, 3))
        bins = np.bincount(a.COUNT, weights=w.reshape(-1, 3, 16).sum((0, 1))) / len(w)
        prior = ((bins + bins[::-1]) / 2 / a.SIZE)[a.COUNT]
        top = ((w @ first) * cnt).reshape(-1, 3).sum(0)
        bot = ((w @ abs(first)) * count).reshape(-1, 3).sum(0)
        rate = np.clip([top[0] / bot[0], top[1:].sum() / bot[1:].sum()], 0.0, 0.98)
    return model(prior, rate)


def grade(dev, scores, ref):
    q = dev.w.task
    pred = {
        k: np.take_along_axis(v.reshape(-1, 4, 3), q[:, :, None], axis=2)[:, :, 0]
        for k, v in scores.items()
    }
    return m.grade(q, h.query(dev.w), pred, ref)


def assess(dev, net):
    s = posterior(c.prefix(dev), net)
    out = {k: restrict(s, k) @ net.target for k in ("tied", "free", "all")}
    return {
        "scores": grade(dev, out, "tied"),
        "type": (s @ TYPE).mean(0).round(9).tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = train(rng)
    return {
        "rate": net.strength.round(8).tolist(),
        "env": [assess(c.draw(rng, 128, i), net) for i in range(c.NENV)],
    }


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), allow_nan=False, sort_keys=True))
