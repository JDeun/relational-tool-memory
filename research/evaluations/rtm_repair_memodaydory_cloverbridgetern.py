"""Carry a shared check through the raw likelihood of a new name order."""

import itertools
import json

import numpy as np
import rtm_repair_memodaydory_mapleskyauk as t
import rtm_repair_memodaydory_mistfordfinch as b
import rtm_repair_memodaydory_ridgewaterlark as h
from rtm_repair_memodaydory_mistfordfinch import g, i
from rtm_repair_memodaydory_ridgewaterlark import a, d, e, paired

SEEDS = range(170501001, 170501005)
SIZES = (6, 8, 10, 12)


class Multi(d.Joint):
    def __init__(self, seed, k, n, size=None, coef=d.COEF):
        super().__init__(seed, 2 + k % 2, n, coef)
        size = SIZES[k // 2] if size is None else size
        rng = np.random.default_rng(seed + 12000)
        self._episode = t.episode(rng, n, size, 0.0)
        self._order = np.where(
            (rng.random(self.n) < 0.55 + 0.45 * self._bit)[:, None],
            np.arange(size),
            i.perm(rng, self.n, size),
        )

    def observe(self):
        self._episode.observe()
        return super().observe()

    def reveal(self):
        assert not self.done
        self.done = True
        x = self._episode

        def rename(y):
            return i.gather(self._order, y)

        x.w.x = x.x = x.x._replace(left=rename(x.x.left), right=rename(x.x.right))
        x.w.answer = rename(x.w.answer)
        return x


def fit(seed):
    return e.train(seed)[0], b.fit(seed)


def draw(seed, k, n, size=None, coef=d.COEF):
    job = Multi(seed, k, n, size, coef)
    w = job.observe()
    j = h.choose(seed, job.n)
    y = job.ask(j)
    return w, j, y, job.reveal()


def weights(rows, j, y):
    m, p, q = rows
    L = 1 + y * a.e.take(p, j)
    H = m + y * a.e.take(q, j)
    assert np.all(L > 0)
    return 0.55 * L + 0.45 * H, 0.45 * (L - H)


def expand(w, j, y, coef):
    o, r = a.a.values(w.z)
    out = np.zeros((2, len(o)))
    alpha, delta = coef[:, j] if coef.ndim == 2 else coef[:, j, np.arange(len(j))]
    for old, new, s, latent in itertools.product((-1, 1), repeat=4):
        b0 = latent * (old if s == 1 else new)
        prior = (
            (1 + old * o)
            * (1 + new * r)
            * (w.z.q if s == 1 else 1 - w.z.q)
            * (1 + w.d * latent)
            / 8
        )
        signal = np.choose(j, [old, new, s])
        weight = prior * (1 + y * (alpha + delta * latent) * signal)
        out[0] += weight * (0.55 + 0.45 * b0)
        out[1] += weight * (0.45 - 0.45 * b0)
    return out


def mix(parts, r):
    return parts[0] * r[0][:, None] + parts[1] * r[1][:, None]


def channels(x, model, prior=False):
    vals, p, pc, u = b.features(x, model)
    if prior:
        u = b.c.u(x.task, model[0], np.full_like(pc, 0.5))
    return b.channels(x.x, x.inv, model[2].kernel, vals, p, u).transpose(1, 0, 2)


def validate(parts, w, j, y, coef):
    r = weights(d.channels(w, coef), j, y)
    alt = expand(w, j, y, coef)
    raw = mix(parts, r)
    ref = mix(parts, alt)
    err = max(
        float(abs(np.asarray(r) - alt).max()),
        float(abs(b.d.norm(raw) - b.d.norm(ref)).max()),
    )
    assert err < 2e-12
    return r, ref, err


def report(x, pred, err, info):
    assert err < 2e-12
    np.testing.assert_array_equal(pred["memory"], pred["direct"])
    return x.evaluate(
        pred,
        error=err,
        info=info,
        changed=int((pred["memory"] != pred["recent"]).sum()),
        conflict=int((pred["memory"] != pred["none"]).sum()),
    )


def controls(w, j, y, coef):
    return {
        "independent": weights(d.channels(w, coef, True), j, y),
        "none": weights(d.channels(w, coef), j, np.zeros_like(y)),
        "recent": weights(paired.recent(w, coef), j, y),
        "erase": weights(d.channels(w._replace(z=a.c.r.erase(w.z)), coef), j, y),
        "reverse": weights(d.channels(w, coef * np.array([[1], [-1]])), j, y),
    }


def trial(seed, k, trained, n=2048):
    coef, model = trained
    w, j, y, x = draw(seed, k, n)
    parts = channels(x, model)
    r, ref, err = validate(parts, w, j, y, coef)
    rows = controls(w, j, y, coef)
    rows["memory"] = r
    pred = {key: t.vote(mix(parts, v)) for key, v in rows.items()}
    pred["direct"] = t.vote(ref)
    flat = channels(x, model, True)
    pred["pooled"] = t.vote(mix(flat, r))
    pred["neither"] = t.vote(mix(flat, rows["independent"]))
    old, new = parts
    separate = (
        b.d.norm(np.where(old.sum(1, keepdims=True) > 0, old, new)),
        b.d.norm(new),
    )
    pred["output"] = t.vote(mix(separate, r))
    gen = g.general(x.x)
    left = pred["independent"]
    right = pred["memory"]
    changed = left != right
    return report(
        x,
        pred,
        err,
        {
            "route": a.counts(j),
            "swap": [
                int((changed & (left == gen)).sum()),
                int((changed & (right == gen)).sum()),
                int((changed & (right != gen) & (left != gen)).sum()),
            ],
        },
    )


def batch(seed):
    trained = fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
