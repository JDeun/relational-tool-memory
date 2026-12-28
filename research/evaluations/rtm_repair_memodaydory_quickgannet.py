"""Learn reliability from past decoded cues and read new ones at the same depth."""

import json

import numpy as np
import rtm_repair_memodaydory_poplarowl as i
import torch

s, e, f, h, c = i.s, i.e, i.f, i.h, i.c
SEEDS = range(90301001, 90301005)


def assess(rng, m, rho, k, system, a, b):
    r, g, cut = e.ledger(rng, a, b)
    gx, gy = i.inputs(rng, g)
    past, read = i.states(system, gx)
    assert torch.equal(past, i.j.forward(system[0], gx) @ system[1])
    weights = [s.trust(m, k, r, u) for u in read]
    raw = s.trust(m, k, r, g)
    dev, obs = e.draw(rng, 128, b)
    rec = e.log(rng, dev)
    t = e.posterior(m, rec)[1]
    target = m.target[e.FLIP]
    x, y = i.inputs(rng, obs)
    base, decoded = i.states(system, x)
    assert torch.equal(base, i.j.forward(system[0], x) @ system[1])
    value = [rho * (w @ f.R) for w in weights]
    general, mem, score = i.bridge(system, x, value[0], t, target, 0)
    second, _, mid = i.bridge(system, x, value[1], t, target, 1)
    assert torch.equal(base, general) and torch.equal(second, general)

    def direct(z):
        return s.product(t, target, z)

    scores = {
        "bridge": score,
        "middle": mid,
        "late": direct(value[2] * decoded[2]),
        "external": direct(value[0] * decoded[0]),
        "raw": direct((rho * (raw @ f.R)) * obs),
        "exact": s.joint(t, target, obs, s.table(k, raw)),
        "remove": t @ target,
        "reverse": direct(-mem),
        "swap": direct(decoded[0] * np.roll(value[0], 1)),
    }
    assert np.array_equal(scores["external"], score)
    ids = np.flatnonzero(r.z)
    j = ids[-1] if len(ids) else 0

    def rebuild(sign):
        edited = r.z.copy()
        edited[j] = sign if len(ids) else 0
        record = r._replace(z=edited)
        w = s.trust(m, k, record, read[0])
        out, new, ans = i.bridge(system, x, rho * (w @ f.R), t, target, 0)
        assert torch.equal(out, general)
        return w, new, ans

    bad = rebuild(-r.z[j])
    correct = rebuild(r.z[j])
    withdrawn = rebuild(c.CANCEL)
    repeat = rebuild(r.z[j])
    undone = rebuild(-r.z[j])
    again = rebuild(c.CANCEL)
    for u, v in zip(
        (weights[0], mem, score) + correct + bad + withdrawn,
        correct + repeat + undone + again,
        strict=True,
    ):
        assert np.array_equal(u, v)

    def pred(z):
        return c.take(z, dev.task) >= 0

    return {
        "scores": h.grade(dev, scores, "remove"),
        "general": int((general.sign() == y).sum()),
        "history": int((past.sign() == gy).sum()),
        "revised": int((pred(score) != pred(bad[2])).sum()),
        "cut": cut,
        "decode": [int((u != obs).sum()) for u in decoded],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    system = i.fit(seed, rng)
    m, rho = e.train(rng)
    k = f.kernel(rho)
    wires = f.links(rng)
    return [assess(rng, m, rho, k, system, wires[u], wires[v]) for u, v in h.PATHS]


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    return h.report([trial(seed) for seed in seeds], seeds, "bridge", 128)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
