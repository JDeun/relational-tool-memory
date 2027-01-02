"""Estimate cause rates and measurement reliability from unsupervised interventions."""

import json

import numpy as np
import rtm_repair_memodaydory_bluerail as m
import rtm_repair_memodaydory_brookmartin as b

SEEDS = range(49901001, 49901004)
LAWS = tuple(np.r_[np.array(w) / sum(w), np.array(law) / 16] for w, law in b.WORLDS)
POL = np.array([-1, 1])
SIGNS = (
    m.OBS[:, None, None, :] * m.PHYSICAL[None, :, None, :] * POL[None, None, :, None]
).reshape(64, 3, 2, 3, 2)
MEANS = SIGNS.mean(4)


def sample(rng, p, n):
    k = rng.choice(3, n, p=p[:3])
    polarity = np.where(rng.random((n, 1)) < (1 + p[3]) / 2, 1, -1)
    noise = np.where(rng.random((n, 6)) < (1 + np.repeat(p[4:], 2)) / 2, 1, -1)
    return m.PHYSICAL[k] * polarity * noise, k


def joint(p):
    z = ((1 + SIGNS * p[None, None, None, 4:, None]) / 2).prod(axis=(3, 4))
    return z * p[None, :3, None] * (1 + p[3] * POL) / 2


def moments(x):
    a = np.sqrt(np.clip((x[:, ::2] * x[:, 1::2]).mean(0), 1 / 64, 0.99**2))
    y = x.reshape(-1, 3, 2).mean(2) / a
    raw = [(1 + (y[:, i] * y[:, j]).mean()) / 2 for i, j in ((0, 1), (0, 2), (1, 2))]
    w = np.maximum(raw, 0.005)
    return np.r_[w / w.sum(), np.clip(-y.prod(1).mean(), -0.99, 0.99), a]


def improve(x, p, shared=True):
    par = p.copy()
    if not shared:
        par[3] = 1.0
    n = len(x)
    counts = np.bincount(m.index(x), minlength=64)

    def quality(z):
        return float(counts @ np.log(z.sum((1, 2))))

    z = joint(par)
    first = score = quality(z)
    steps = 0
    for _ in range(48):
        w = z * (counts / z.sum((1, 2)))[:, None, None]
        pi = (w.sum((0, 2)) + 0.25) / (n + 0.75)
        u = (w * POL).sum() / (n + 0.5) if shared else 1.0
        a = np.einsum("ijk,ijkl->l", w, MEANS) / (n + 0.25)
        new = np.r_[pi, u, np.clip(a, 1 / 64, 0.999)]
        candidate = joint(new)
        value = quality(candidate)
        if value <= score + 1.0e-10:
            break
        steps += 1
        score, par, z = value, new, candidate
    return par, steps, score - first


def choose(p, paired):
    if not paired:
        return p > 0.5
    return np.eye(3, dtype=bool)[np.argmax(p, axis=1)]


def evaluate(law, est, base, data):
    mass = joint(law).sum(2)
    prob = m.post(joint(est).sum(2))
    initial = m.post(joint(base).sum(2))
    out = []
    for paired in (False, True):
        a = choose(prob, paired)
        d = choose(initial, paired)
        out.append(
            m.grade(mass, a, d)[:2] + m.grade(mass, a, d)[3:5] + m.sampled(a, *data)
        )
    return out


def trial(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for law in LAWS:
        test = (*sample(rng, law, 4096), m.asks(rng, 4096))
        batches = []
        for n in (96, 1536):
            x = sample(rng, law, n)[0]
            p = moments(x)
            em, it, gain = improve(x, p)
            solo = improve(x, p, False)[0]
            arms = {"moment": p, "fit": em, "independent": solo, "oracle": law}
            batches.append(
                {
                    "gain": gain,
                    "steps": it,
                    "estimate": em.tolist(),
                    "arms": {k: evaluate(law, v, p, test) for k, v in arms.items()},
                }
            )
        rows.append(batches)
    return {"seed": seed, "env": rows}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
