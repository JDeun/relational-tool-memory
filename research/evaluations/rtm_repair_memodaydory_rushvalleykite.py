"""Infer whether to trust the public task signal from fourteen noisy confirmations."""

import json

import numpy as np
import rtm_repair_memodaydory_silverharrierjay as c
from rtm_repair_memodaydory_silverharrierjay import q, s

SEEDS = range(159601001, 159601005)
ERR = np.array([0.12, 0.8])
REPLY = np.array([[0.92, 0.08], [0.08, 0.92]])


class Job(c.Job):
    def __init__(self, seed, n, k):
        rng = np.random.default_rng(seed)
        self.w = q.World(rng, n, 0)
        self.x = self.w.x
        t = rng.integers(2, size=(n, 16))
        rates = np.full(16, ERR[k % 2])
        if k in (2, 3):
            rates[-2:] = ERR[1 - k % 2]
        f = t ^ (rng.random(t.shape) < rates)
        f[rng.random(t.shape) < 0.2] = 2
        if k in (6, 7):
            f[:, :14] = 2
        obs = t ^ (rng.random(t.shape) < 0.08)
        if k in (4, 5):
            obs = np.where(f == 2, obs, f)
        self.peers = f[:, :14], obs[:, :14]
        self._t = t[:, 14:].ravel()
        self._obs = obs[:, 14:].ravel()
        self.flag = f[:, 14:].ravel()
        self.coin = rng.integers(2, size=n)
        self.general = np.where(self.x.mode, self.x.right, self.x.left)
        self.calls = 0


def weights(peers):
    f, a = peers
    same = (f == a).sum(1)
    diff = ((f != 2) & (f != a)).sum(1)
    rate = (1 - ERR) * 0.92 + ERR * 0.08
    return c.norm(rate ** same[:, None] * (1 - rate) ** diff[:, None])


def types(flag):
    rate = np.where(flag[:, None] == 1, 1 - ERR, ERR)
    rate = np.where(flag[:, None] == 2, 0.5, rate)
    return np.stack([1 - rate, rate], 2)


def combine(pair, wt):
    return np.einsum("nea,neb,ne->nab", pair[0], pair[1], wt)


def distribution(terms, prob, wt, j, ans):
    parts = [
        (prob[i::2] * (REPLY[ans] if i == j else 1.0)) @ terms[i::2] for i in range(2)
    ]
    return combine(parts, wt)


def plans(terms, prob, wt, coin):
    values = []
    for j in range(2):
        p = [distribution(terms, prob, wt, j, a) for a in (0, 1)]
        assert np.max(abs((p[0] + p[1]).sum((1, 2)) - 1)) < 2.0e-12
        values.append(sum(v.max((1, 2)) for v in p))
    val = np.column_stack(values)
    return c.select(val.ravel(), coin), val


def winner(p):
    return (p >= p.max(-1, keepdims=True) - 1.0e-14).argmax(-1)


def read(terms, prob, wt, side, ans, check=False):
    p = prob.copy()
    ix = 2 * np.arange(len(side)) + side
    p[ix] *= REPLY[ans, None, :]
    inputs = p @ terms
    joint = combine([inputs[::2], inputs[1::2]], wt)
    err = 0.0
    if check:
        full = np.zeros_like(joint)
        for e in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    mass = wt[:, e] * p[::2, e, a] * p[1::2, e, b]
                    full += (
                        mass[:, None, None]
                        * terms[::2, a, :, None]
                        * terms[1::2, b, None, :]
                    )
        err = float(abs(full - joint).max())
        assert err < 2.0e-12
    key = winner(joint.reshape(-1, 16))
    both = np.column_stack([key // 4, key % 4]).ravel()
    indiv = np.column_stack([winner(joint.sum(2)), winner(joint.sum(1))]).ravel()
    local = winner((inputs * wt.repeat(2, axis=0)[:, :, None]).sum(1))
    return both, indiv, local, err


def trial(seed, k, model, n=2048):
    job = Job(seed, n, k)
    r = q.margin(model, job.w.record(), job.x)
    terms = np.stack([s.O[job.general], c.tool(job.x, r)], 1)
    prob = types(job.flag)
    wt = weights(job.peers)
    choices = {
        "memory": wt,
        "random": wt,
        "ignore": np.full_like(wt, 0.5),
        "fixed": np.tile([1.0, 0.0], (n, 1)),
        "hard": np.eye(2)[wt.argmax(1)],
    }
    pred = {}
    info = {}
    for tag, w in choices.items():
        side, val = plans(terms, prob, w, job.coin)
        if tag == "random":
            side = job.coin
        m, a, b, e = read(terms, prob, w, side, job.ask(side), tag == "memory")
        if tag == "memory":
            ref = side
            values = val
            err = e
            pred.update(single=s.O[a], local=s.O[b])
        pred[tag] = s.O[m]
        info[tag] = [
            int((ref != side).sum()),
            float((values[np.arange(n), ref] - values[np.arange(n), side]).sum()),
        ]
    assert job.calls == n * len(choices) and job.w.calls == 16 * n
    return dict(
        **job.evaluate(pred),
        info=info,
        error=err,
        tied=int((abs(values[:, 0] - values[:, 1]) <= 1e-12).sum()),
        changed=int((wt[:, 0] > 0.5).sum()),
        conflict=int((pred["single"].argmax(1) != pred["local"].argmax(1)).sum()),
    )


def batch(seed):
    model = q.fit(seed)
    return [model, [trial(seed + 100 * k, k, model) for k in c.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
