"""Predict fresh tool answers via a return-dependent retention computation."""

import json

import numpy as np
import rtm_repair_memodaydory_fernwatertern as r
import rtm_repair_memodaydory_northshorekite as gate
import rtm_repair_memodaydory_oaktidefalcon as s
from rtm_repair_memodaydory_fernwatertern import a
from rtm_repair_memodaydory_oaktidefalcon import b, d, i, m, t, v

SEEDS = range(166501001, 166501005)


class Case(s.Snapshot):
    def __init__(self, rng, n, size, context, h):
        self.history, state = t.history(rng, n, h, v.MODELS)
        self.t = t.episode(rng, n, size, 0.0)
        law = 0.55 + 0.9 * context._target * (state - 0.5)
        self._order = np.where(
            (rng.random(2 * n) < law)[:, None],
            np.arange(size),
            i.perm(rng, 2 * n, size),
        )


def draw(seed, k, n, size=8, h=0.05):
    rng = np.random.default_rng(seed)
    w = a.World(rng, 2 * n, a.PARAM[k], k == 7)
    job = Case(rng, n, size, w, h)
    return w, job, job.observe()


def masses(x, model):
    v0, origin, _, u = b.features(x, model)
    return b.channels(x.x, x.inv, model[2].kernel, v0, origin, u).transpose(1, 0, 2)


def solve(log, h=0.05):
    z = m.odds(log, g=0.45)
    return m.filter_state(z, h), m.direct(z, h)


def vote(parts, p, beta):
    return t.vote(s.mix(parts, gate.link(p, beta)))


def report(x, model, log, rates, err, info, h=0.05):
    parts = masses(x, model)
    p, ref = solve(log, h)
    y = s.mix(parts, gate.link(p, rates["memory"]))
    z = s.mix(parts, gate.link(ref, rates["direct"]))
    err = max(err, float(abs(d.norm(y) - d.norm(z)).max()), float(abs(p - ref).max()))
    pred = {
        k: vote(parts, ref if k == "direct" else p, value) for k, value in rates.items()
    }
    assert err < 2e-12 and np.array_equal(pred["memory"], pred["direct"])
    return x.evaluate(
        pred,
        error=err,
        info=info,
        changed=int((pred["memory"] != pred["recent"]).sum()),
        conflict=int((pred["memory"] != pred["dynamic"]).sum()),
    )


def trial(seed, k, net, model, n=2048):
    w, job, log = draw(seed, k, n)
    rates, err, count = r.compare(w, net)
    rates.update(
        flat=0.0,
        prior=a.direct(w.obs._replace(q=w.pi)),
        known=a.direct(r.reverse(w)) if k == 7 else rates["dynamic"],
    )
    return report(job.t, model, log, rates, err, {"route": count})


def batch(seed):
    net, stat = r.train(seed)
    model = b.fit(seed)
    return [stat, [trial(seed + 100 * k, k, net, model) for k in a.a.CASES]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
