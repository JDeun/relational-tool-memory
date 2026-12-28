"""Separate the history before a maintenance notice from evidence acquired later."""

import json

import numpy as np
import rtm_repair_memodaydory_willowfinch as w

SEEDS = range(50801001, 50801065)
TIMES = (0, 3, 6, 12)


def split(old):
    return np.stack((old / 2, (1 - old) / 10))


def metrics(wiring, post, mass):
    p = w.predict(post, wiring)
    n = ((p[:, None, :] > 0.5) == w.m.TRUTH[None, :, :]).sum(2)
    return np.array([(mass * n / 3).sum(), (mass * n * (n - 1) / 6).sum()])


def follow(old, post, law, index, obs, causes, noise, actions):
    # Keep the two branches separate even when their sum can be used for decisions.
    x = split(old)
    reset = np.ones(6) / 6
    mass = w.r.joint(law).sum(2)[:, w.PERM[index]]
    results = []
    for j in range(13):
        if j in TIMES:
            keep = w.normalize(x[0])
            results.append(
                (
                    np.stack([metrics(v, post, mass) for v in (keep, reset, x.sum(0))]),
                    float(x[1].sum()),
                )
            )
        if j == 12:
            break
        q = actions[j]
        y = w.intervene(causes[j], q, w.PERM[index]) ^ int(noise[j])
        likelihood = w.factor(post, obs[j], q, y)
        reset = w.normalize(reset * likelihood)
        x = w.normalize(x * likelihood)
    return np.stack([a for a, _ in results]), np.array([b for _, b in results])


def experiment(rng, law):
    index, p, source = w.prepare(rng, law, 12)
    steps, prior_log, utterances = w.intervene_all(p, *source, True)
    old = steps[-1].copy()
    archive = tuple(zip(prior_log, utterances, strict=True))
    change = (index + int(rng.integers(1, 6))) % 6
    raw, cause = w.r.sample(rng, law, 12)
    obs = w.m.index(raw)
    noise = rng.random(12) < 0.125
    actions = np.concatenate([rng.permutation(3) for _ in range(4)])
    results = [
        follow(old, p, law, i, obs, cause, noise, actions) for i in (index, change)
    ]
    assert np.array_equal(steps[-1], old)
    assert tuple(zip(prior_log, utterances, strict=True)) == archive
    assert all(abs(a[1][0] - 0.5) < 1.0e-12 for a in results)
    return np.stack([a for a, _ in results]), np.stack([b for _, b in results])


def study(seeds=SEEDS):
    out = []
    belief = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        data = [experiment(rng, law) for law in w.LAWS]
        out.append(np.stack([a for a, _ in data]))
        belief.append(np.stack([b for _, b in data]))
    per = np.stack(out).mean(1)
    focus = per[:, :, 2].mean(1)
    intervals = []
    for i in (0, 1):
        v = focus[:, 2] - focus[:, i]
        avg = v.mean(0)
        err = 1.96 * v.std(0, ddof=1) / np.sqrt(len(v))
        intervals.append(
            {
                "mean": avg.tolist(),
                "lo": (avg - err).tolist(),
                "hi": (avg + err).tolist(),
            }
        )
    return {
        "seeds": list(seeds),
        "mean": per.mean(0).tolist(),
        "changes": np.stack(belief).mean((0, 1)).tolist(),
        "interval": intervals,
        "sites": np.stack(out).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
