"""Select the first test before learning whether the next command will change."""

import json

import numpy as np
import rtm_repair_memodaydory_orchardfinch as h

d, c, e, f = h.d, h.c, h.e, h.f
SEEDS = range(81101001, 81101009)


def options(t, task):
    old = h.aware(t, task)
    new = h.aware(t, (task + 1) % 3)
    prior = e.choose(old, True)
    uniform = e.choose(e.grid(t), True)
    values = ((old.max(3) + new.max(3)) * e.P[None, :, None]).sum(1) / 2
    chosen = e.arg(values)
    assert np.allclose(
        values.max(1), values[np.arange(len(t)), chosen], atol=2.0e-12, rtol=0
    )
    ids = {"mix": chosen, "original": prior.first, "uniform": uniform.first}
    return prior, ids, values, old, new


def assess(dev, net, mat, shift):
    s = d.posterior(c.prefix(dev), net)
    t = e.moments(s, mat)
    prior, ids, values, old, new = options(t, dev.w.task)
    current = np.where(shift[:, None, None, None], new, old)
    q = (dev.w.task + shift[:, None]) % 3
    changed = dev._replace(w=dev.w._replace(task=q))
    plans = {k: h.second(current, i) for k, i in ids.items()}
    plans.update(oracle=e.choose(current, True), stale=prior)
    scores = {}
    correct = {}
    stats = {}
    for key, plan in plans.items():
        ledger = f.execute(dev, plan, 0.90)
        p = f.posterior(net, s, ledger) @ net.target
        scores[key] = p
        hit = np.take_along_axis(p.reshape(-1, 4, 3), q[:, :, None], axis=2)[:, :, 0]
        target = f.h.query(changed.w)
        correct[key] = (
            f.m.infer(target.side, target.reading, hit) == target.result
        ).all(2)
        diff = values.max(1) - values[np.arange(len(s)), plan.first]
        stats[key] = (
            [int((plan.first != ids["mix"]).sum()), round(float(diff.sum() * 1.82), 9)]
            if key in ids
            else None
        )

    def changes(key):
        z = correct["mix"]
        v = correct[key]
        return [
            int((m[:, None] & a).sum())
            for m in (~shift, shift)
            for a in (z & ~v, v & ~z)
        ]

    grades = d.grade(changed, scores, "mix")
    for k, v in correct.items():
        assert grades[k][2] == int(v.sum())
    return {
        "scores": grades,
        "stats": stats,
        "changes": {k: changes(k) for k in plans},
        "switched": int(shift.sum()),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    mat = e.matrix(net)
    return [
        assess(c.draw(rng, 128, i), net, mat, rng.random(128) < 0.5)
        for i in range(c.NENV)
    ]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
