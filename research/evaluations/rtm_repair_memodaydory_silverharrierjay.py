"""A hidden task type, equal observation distributions, and a single paid confirmation."""

import json
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_snowcaperobin as s
from rtm_repair_memodaydory_snowcaperobin import q

SEEDS = range(158801001, 158801005)
CASES = range(8)


class Cal(NamedTuple):
    prior: np.ndarray
    emission: np.ndarray
    reply: np.ndarray


def signals(rng, n, k):
    t = (rng.random(2 * n) < (0.8 if k == 4 else 0.5)).astype(int)
    err = {0: 0.0, 3: 0.35, 7: 0.8}.get(k, 0.12)
    mask = rng.random(2 * n) < {0: 0.0, 2: 1.0}.get(k, 0.2)
    flag = np.where(mask, 2, t ^ (rng.random(2 * n) < err))
    coin = rng.integers(2, size=n)
    obs = t ^ (rng.random(2 * n) < 0.08)
    if k == 6:
        obs = np.where(mask, obs, flag)
    return t, flag, coin, obs


def norm(x):
    return x / x.sum(-1, keepdims=True)


def calibrate(seed, n=8192):
    t, flag, coin, obs = signals(np.random.default_rng(seed + 2000), n, 1)
    ix = np.arange(n) * 2 + coin

    def estimate(u, v, count):
        return norm(
            1.0 + np.bincount(count * u + v, minlength=2 * count).reshape(2, count)
        )

    return Cal(
        norm(1.0 + np.bincount(t, minlength=2)),
        estimate(t, flag, 3),
        estimate(t[ix], obs[ix], 2),
    )


class Job:
    def __init__(self, seed, n, k):
        rng = np.random.default_rng(seed)
        self.w = q.World(rng, n, 3 if k == 5 else 0)
        self.x = self.w.x
        self._t, self.flag, self.coin, self._obs = signals(rng, n, k)
        self.known = k == 0
        self.general = np.where(self.x.mode, self.x.right, self.x.left)
        self.calls = 0

    def ask(self, side):
        assert side.shape == self.coin.shape and np.isin(side, [0, 1]).all()
        self.calls += len(side)
        return self._obs[2 * np.arange(len(side)) + side]

    def evaluate(self, prob):
        target = np.where(self._t, self.w.answer, self.general)
        pred = {k: v.argmax(1) for k, v in prob.items()}
        good = pred["memory"] == target
        scores = {k: q.score(target, pred["memory"], a) for k, a in pred.items()}
        groups = {}
        for key, a in pred.items():
            right = a == target
            groups[key] = [
                [
                    int(z.sum())
                    for z in (
                        mask,
                        mask & right,
                        mask & good & ~right,
                        mask & ~good & right,
                    )
                ]
                for mask in (self._t == 0, self._t == 1)
            ]
        return {"scores": scores, "groups": groups}


def prior(cal, flag, known=False):
    if known:
        return np.eye(2)[flag]
    return norm(cal.prior * cal.emission[:, flag].T)


def update(cal, w, side, ans):
    result = w.copy()
    ix = 2 * np.arange(len(side)) + side
    result[ix] = norm(result[ix] * cal.reply[:, ans].T)
    return result


def tool(x, r):
    # Marginalize the two possible origins of a report.
    y = np.arange(4)
    a = x.left[:, None] == y
    b = x.right[:, None] == y
    eq = (x.left == x.right)[:, None]

    def mass(up, down):
        return np.where(up, 0.78, 0.22 / 3) * (
            0.55 * eq + 0.45 * np.where(down, 0.42, 0.58 / 3)
        )

    p = (1 + r[:, None]) / 2
    return norm(p * mass(a, b) + (1 - p) * mass(b, a))


def select(x, coin):
    gap = x[1::2] - x[::2]
    return np.where(abs(gap) <= 1e-12, coin, gap > 0).astype(int)


def blend(terms, w):
    return (terms * w[:, :, None]).sum(1)


def plan(terms, w, cal, coin, check=False):
    t = terms * w[:, :, None]
    after = cal.reply.T @ t
    v = t.sum(1).max(-1)
    gain = after.max(2).sum(1)
    value = np.column_stack([gain[::2] * v[1::2], gain[1::2] * v[::2]])
    err = 0.0
    if check:
        current = t.sum(1)
        for j in range(2):
            full = after[j::2, :, :, None] * current[1 - j :: 2, None, None, :]
            err = max(err, float(abs(full.max((2, 3)).sum(1) - value[:, j]).max()))
        assert err < 2e-12
    return select(value.ravel(), coin), value, err


def trial(seed, k, model, cal, n=2048):
    job = Job(seed, n, k)
    log = job.w.record()
    r = q.margin(model, log, job.x)
    terms = np.stack([s.O[job.general], tool(job.x, r)], 1)
    w = prior(cal, job.flag, job.known)
    side, val, err = plan(terms, w, cal, job.coin, True)
    choose = {
        "memory": side,
        "random": job.coin,
        "uncertain": select(-abs(w[:, 0] - 0.5), job.coin),
    }
    pred = {}
    info = {}
    for key, j in choose.items():
        response = job.ask(j)
        post = update(cal, w, j, response)
        pred[key] = blend(terms, post)
        info[key] = [
            int((side != j).sum()),
            float((val[np.arange(n), side] - val[np.arange(n), j]).sum()),
        ]
        if key == "memory":
            pred["hard"] = terms[np.arange(2 * n), post.argmax(1)]
    pred.update(ignored=blend(terms, w), general=terms[:, 0], tool=terms[:, 1])
    assert job.w.calls == 16 * n and job.calls == 3 * n
    return dict(
        **job.evaluate(pred),
        info=info,
        error=err,
        tied=int((abs(val[:, 0] - val[:, 1]) <= 1e-12).sum()),
        conflict=int((job.general != terms[:, 1].argmax(1)).sum()),
    )


def batch(seed):
    model = q.fit(seed)
    cal = calibrate(seed)
    return [
        [t.tolist() for t in cal],
        [trial(seed + 100 * k, k, model, cal) for k in CASES],
    ]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
