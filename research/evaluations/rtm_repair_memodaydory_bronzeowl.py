"""Late delivery replaces earlier evidence for the same action and device."""

import json

import numpy as np
import rtm_repair_memodaydory_mottledrail as m

e, f, p, d, c = m.e, m.f, m.p, m.d, m.c
SEEDS = range(86101001, 86101009)
KEYS = ("timeout", "final", "timing", "withdraw", "twice")


def event(net, r, late, sign, key):
    old = d.likelihood(net, r.i, r.y, 1.0)
    if key == "timeout":
        return old
    if key == "withdraw":
        return np.ones_like(old)
    rate = net.rate.T[r.i]
    gamma = 0.30 + 0.40 * rate
    mean = net.probe.T[r.i]
    observed = (1 + mean * sign[:, None]) / 2 if key != "timing" else 1.0
    tail = (1 - rate) * np.where(late[:, None], gamma * observed, 1 - gamma)
    if key == "twice":
        tail = tail * (1 - rate)
    return np.where((r.y == 0)[:, None], tail, old)


def mass(models, record, key):
    r, late, sign = record
    s = d.posterior(models[0], r.hist)
    probs = []
    for net in models:
        b = d.likelihood(net, r.j, r.z, r.due)
        a = event(net, r, late, sign, key)
        probs.append((s * a * b).sum(1))
    return np.log(np.stack(probs, 1))


def direct(data):
    prior = f.PRIOR
    path = (np.diag(prior) + prior[:, None] * prior[None, :]) / 2
    for a in data[:24]:
        path *= np.exp(a)[:, None]
        path /= path.sum()
    for a in data[24:]:
        path *= np.exp(a)[None, :]
        path /= path.sum()
    return path.sum(0)


def acquire(rng, mode):
    ep = p.draw(rng, 24, mode)
    r = p.log(ep)
    return (r, *p.later(ep, r))


def assess(rng, models, before, after):
    history = [acquire(rng, i) for i in (before, after)]
    ids = [(r.i.tobytes(), r.j.tobytes(), r.z.tobytes()) for r, _, _ in history]
    mask = np.concatenate([r.y == 0 for r, _, _ in history])
    late = np.concatenate([k for _, k, _ in history])
    assert not (late & ~mask).any()
    ep = p.draw(rng, 128, after)
    v = ep.dev
    rec = p.log(ep)
    raw, prob = e.evaluate(models, d.posterior(models[0], rec.hist), rec)
    _truth, side, value = c.query(v, v.task)
    book = np.zeros((48, 3))
    saved = {}
    scores = {}
    err = 0.0

    def rebuild(key):
        return np.concatenate([mass(models, r, key) for r in history])

    for key in (*KEYS, "timeout", "final"):
        new = rebuild(key)
        changed = (book != new).any(1)
        book[changed] = new[changed]
        w = m.update(book[:24], book[24:])
        pred = e.average(w, raw, prob)
        answer = c.infer(c.take(pred, v.task), side, value)
        snap = tuple(x.tobytes() for x in (book, w, pred, answer))
        if key in saved:
            assert saved[key] == snap
        saved[key] = snap
        scores[key] = pred
        err = max(err, float(abs(direct(new) - w).max()))
        if key == "timeout":
            np.testing.assert_allclose(
                new,
                np.concatenate([m.likelihood(models, r) for r, _, _ in history]),
                atol=1e-12,
                rtol=0,
            )
        if key == "final":
            wf = w
        if key == "twice":
            wt = w
    assert err < 1.0e-11
    assert ids == [(r.i.tobytes(), r.j.tobytes(), r.z.tobytes()) for r, _, _ in history]
    truth_mode = p.TRUTH[after]

    def wrong(w):
        return int(truth_mode >= 0 and w.max() >= 0.97 and w.argmax() != truth_mode)

    x, y = [c.take(scores[k], v.task) for k in ("final", "twice")]
    return {
        "error": err,
        "scores": c.grade(v, v.task, scores, "final"),
        "counts": [
            int(mask.sum()),
            int(late.sum()),
            int(((x >= 0) != (y >= 0)).sum()),
            wrong(wf),
            wrong(wt),
        ],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    models = p.hypotheses(p.train(rng))
    return [assess(rng, models, a, b) for a, b in m.PATHS]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
