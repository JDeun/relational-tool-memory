"""Choose a utility weight on an independent unlabeled cohort."""

import json

import numpy as np
import rtm_repair_memodaydory_shorepinehawk as e
from rtm_repair_memodaydory_shorepinehawk import a, d

SEEDS = range(169101001, 169101005)
GRID = (1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 6, 8, 12, 16, 24)


def weighted(w, L):
    return w._replace(u=w.u / (w.u + L * (1 - w.u)))


def expected(w, policy, truth, rows, act):
    m, p, q = truth
    ix = np.minimum(act, 2)
    prob = a.e.take(p, ix)
    corr = a.e.take(q, ix)
    result = np.zeros_like(m)
    total = np.zeros_like(m)
    for x in a.SIGNS:
        for sign in a.SIGNS:
            z = sign * (act < 3)
            pr = (1 + x * w.lam * m + z * (prob + x * w.lam * corr)) * 0.25
            total += pr
            y = d.predict(policy, rows, act, z, x)
            result += pr * (1 - w.u) * (y == 1)
    assert float(abs(total - 1).max()) < 2e-12
    return float(result.sum())


def pool(batch):
    records = a.a.Record(
        *(np.concatenate(x, axis=-1) for x in zip(*(v.z for v in batch)))
    )
    return a.View(records, *(np.concatenate(x) for x in zip(*(v[1:] for v in batch))))


def calibrate(seed, coef, n=512):
    w = pool([d.Joint(seed + 12000 + 100 * k, k, n).observe() for k in range(8)])
    truth = d.channels(w, coef)
    control = d.controls(w, coef)
    fixed, unseen = [
        expected(w, w, truth, *control[k]) for k in ("independent", "none")
    ]
    num = float((1 - w.u).sum())
    target = min(num, max(fixed, unseen) + 0.005 * num)
    for L in GRID:
        policy = weighted(w, L)
        act = a.choice(d.gains(policy, truth))
        value = expected(w, policy, truth, truth, act)
        if value >= target - 1e-12:
            break
    return L, [num, fixed, unseen, target, value]


def trial(seed, k, coef, L, n=2048):
    job = d.Joint(seed, k, n)
    w = job.observe()
    policy = weighted(w, L)
    act, ix, rows, _val = e.selection(policy, coef)
    full = e.expanded(w, coef)
    ref = a.choice(d.gains(policy, full))
    assert np.array_equal(act, ref)
    err = max(
        float(abs(p - q[ix] if q.ndim == 1 else p - q[:, ix]).max(initial=0.0))
        for p, q in zip(rows, full)
    )
    other = d.controls(w, coef)
    actual = d.channels(w, coef)
    other["dynamic"] = (actual, a.choice(d.gains(w, actual)))
    other["safe"] = (actual, a.choice(d.gains(w, actual, True)))
    replies = {key: job.ask(i) for key, (_, i) in other.items()}
    y = job.ask(act)
    x = job.reveal()
    pred = {key: d.predict(w, r, i, replies[key], x) for key, (r, i) in other.items()}
    pred.update(
        memory=e.active_answer(policy, x, act, y, ix, rows),
        direct=d.predict(policy, full, ref, y, x),
    )
    for key in ("safe", "dynamic"):
        pred["post" if key == "dynamic" else "safe"] = np.maximum(
            pred[key], pred["none"]
        )
    assert np.all(pred["safe"] >= pred["none"])
    return job.score(
        pred,
        err,
        {
            "route": a.counts(act),
            "comparison": [
                int((other[key][1] < 3).sum())
                for key in ("dynamic", "safe", "independent")
            ],
        },
    )


def batch(seed):
    coef, _, stat = e.train(seed)
    L, record = calibrate(seed, coef)
    return [[L, record, stat], [trial(seed + 100 * k, k, coef, L) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
