"""Act once before the new report, using predicted version recovery."""

import json

import numpy as np
import rtm_repair_memodaydory_paleharborrobin as i
from rtm_repair_memodaydory_paleharborrobin import a, c, e, f, g, h

SEEDS = range(177901001, 177901005)


def branches(rows):
    m, p, q = rows
    for z in (-1, 1):
        L = 1 + z * p
        H = m + z * q
        yield 0.55 * L + 0.45 * H, 0.45 * (L - H)


def version(rows):
    return sum(np.maximum(x, y) for x, y in branches(rows)) * 0.5


def selector(w, u, log, model, coef):
    return version(h.channel(w, coef, "memory")).argmax(0)


def observe(seed, k, n, trained, rule):
    coef, model = trained
    job = g.job(seed, k, n)
    w = job.observe()
    session = job._episode
    u = e.types(session, model[0])
    valid = 1 - 2 * u <= 2 * job.size * f.b.d.TOL
    if rule == "random":
        loc = e.h.choose(seed, job.n)
    elif rule == "simple":
        loc = version(h.channel(w, coef, "independent")).argmax(0)
    elif isinstance(rule, int):
        loc = np.full(job.n, rule)
    else:
        loc = rule(w, u, (session.inv, session.log, job.size), model, coef)
    act = np.where(valid, loc, 3)
    y = job.ask(act)
    x = job.reveal()
    v = f.view(x, model, u)
    parts = f.channels(v, model[2])
    r = c.weights(h.channel(w, coef, "memory"), np.minimum(act, 2), y)
    return f.vote(v.labels, c.mix(parts, r)), w, act, y, x, parts


def trial(seed, k, trained, n=2048, rule=selector, more=None):
    coef, model = trained
    out, w, act, y, x, _parts = observe(seed, k, n, trained, rule)
    idx = np.minimum(act, 2)
    full = e.channels(x, model, 1)
    r, ref, err = c.validate(full, w, idx, y, coef)
    control = c.controls(w, idx, y, coef)
    control["recent"] = c.weights(h.channel(w, coef, "recent"), idx, y)
    ind = control["independent"]
    shifted = i.shift(c.mix(full, ind), full, r[0] - ind[0])
    err = max(err, float(abs(shifted - ref).max()))
    names = np.broadcast_to(np.arange(x.size), ref.shape)
    pred = {key: g.wide(full, val) for key, val in control.items()}
    pred.update(memory=out, direct=f.vote(names, ref), output=f.vote(names, shifted))
    np.testing.assert_array_equal(out, pred["output"])
    switches = []
    cases = (
        {"random": "random", "simple": "simple", "old": 0, "new": 1, "mark": 2}
        if more is None
        else more
    )
    for name, policy in cases.items():
        other, _, action, _, _, _ = observe(seed, k, n, trained, policy)
        assert np.array_equal(act == 3, action == 3)
        switches.append(int((action != act).sum()))
        pred[name] = other
    return c.report(x, pred, err, {"route": a.counts(act), "actions": switches})


def batch(seed):
    trained = c.fit(seed)
    return [0, [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
