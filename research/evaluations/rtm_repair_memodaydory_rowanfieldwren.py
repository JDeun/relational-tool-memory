"""Use two possible versions of a cyclic interface to predict one future answer."""

import json

import numpy as np
import rtm_repair_memodaydory_bluebaygull as subset
import rtm_repair_memodaydory_graniteridgeauk as guard
from rtm_repair_memodaydory_cloverbridgetern import a, b, d, h, i
from rtm_repair_memodaydory_graniteridgeauk import c, g, t

SEEDS = range(170901001, 170901005)


class Cycle(d.Joint):
    def __init__(self, seed, k, n, coef=d.COEF, step=None, size=None):
        super().__init__(seed, 2 + k % 2, n, coef)
        self.step = int(k >= 4) if step is None else step
        self.size = (6, 8)[k // 2 % 2] if size is None else size
        rng = np.random.default_rng(seed + 12000)
        self._episode = t.episode(rng, n, self.size, 0.0)
        self._stay = rng.random(2 * n) < 0.55 + 0.45 * self._bit

    def observe(self):
        self._episode.observe()
        return super().observe()

    def reveal(self):
        assert not self.done
        self.done = True
        x = self._episode

        def name(v, move=0):
            pos = (i.gather(x.inv, v) + move) % self.size
            return i.gather(x.order, np.where(self._stay, pos, -pos % self.size))

        x.w.x = x.x = x.x._replace(left=name(x.x.left), right=name(x.x.right))
        x.w.answer = name(x.w.answer, self.step)
        return x


def observe(job):
    w = job.observe()
    j = h.choose(job.seed, job.n)
    y = job.ask(j)
    return w, j, y, job.reveal()


def types(x, kind, prior=False):
    pc = np.full(len(x.x.mode), 0.5) if prior else b.c.posterior(kind.rate, x.typ)
    return b.c.u(x.task, kind, pc)


def origin(x, base, idx):
    obs = subset.sub(x.x, idx)
    inv = x.inv[idx]
    log = type(x.log)(*(v[:, idx] for v in x.log))
    return b.e.belief(
        base, b.e.kernel(base, x.size), b.coordinates(inv, obs), b.align(inv, log)
    )


def branch(x, mat, idx, p, u, reverse, step):
    obs = subset.sub(x.x, idx)
    inv = x.inv[idx]
    if reverse:
        inv = (-inv) % x.size
    mass = b.d.rows(mat, b.coordinates(inv, obs))
    raw = p[:, None] * mass[:, 0] + (1 - p[:, None]) * mass[:, 1]
    raw = np.take_along_axis(raw, (inv - step) % x.size, 1)
    pub = np.arange(x.size) == g.general(obs)[:, None]
    return u[:, None] * raw + (1 - u[:, None]) * raw.sum(1, keepdims=True) * pub


def channels(x, model, step, prior=False, idx=None):
    if idx is None:
        idx = np.arange(len(x.x.mode))
    u = types(x, model[0], prior)[idx]
    p = origin(x, model[1], idx)
    mat = b.e.kernel(model[2], x.size)
    return np.stack([branch(x, mat, idx, p, u, k, step) for k in (False, True)])


def trial(seed, k, trained, n=2048):
    coef, model = trained
    job = Cycle(seed, k, n)
    w, j, y, x = observe(job)
    parts = channels(x, model, job.step)
    r, ref, err = c.validate(parts, w, j, y, coef)
    rows = c.controls(w, j, y, coef)
    base = t.vote(c.mix(parts, rows["independent"]))
    raw = t.vote(c.mix(parts, r))
    pub = g.general(x.x)
    pred = guard.contrasts(x, base, raw)
    del pred["opposite"]
    pred["direct"] = guard.guard(pub, base, t.vote(ref))
    for label in ("none", "recent", "erase", "reverse"):
        pred[label] = t.vote(c.mix(parts, rows[label]))
    flat = channels(x, model, job.step, True)
    pred["pooled"] = guard.guard(
        pub, t.vote(c.mix(flat, rows["independent"])), t.vote(c.mix(flat, r))
    )
    result = c.report(
        x,
        pred,
        err,
        {
            "changes": [
                int((pred[key] != base).sum())
                for key in ("dynamic", "memory", "strict")
            ],
            "route": a.counts(j),
        },
    )
    assert result["groups"]["independent"][0][3] == 0
    return result


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
