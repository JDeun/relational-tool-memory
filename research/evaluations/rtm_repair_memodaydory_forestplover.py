"""Observable likelihood estimation for a two-stream latent jump filter."""

import json

import numpy as np
import rtm_repair_memodaydory_goldenquail as g

SEEDS = range(48101001, 48101004)
N = (512, 8192)


def density(p):
    v, e, *w = p
    a = b = np.ones((64, 3)) * 0.5
    da = db = np.zeros((2, 64, 3))
    for j in range(6):
        if j:
            s = np.where(np.arange(2, 5) == j, -0.5, 0.5)
            center = (a + b) / 2
            delta = (a - b) * s
            dc = (da + db) / 2
            dd = (da - db) * s * v
            dd[0] += delta
            a, b = center + v * delta, center - v * delta
            da, db = dc + dd, dc - dd
        r = g.R[:, j, None] * 0.5
        da = da * (0.5 + e * r)
        db = db * (0.5 - e * r)
        da[1] += a * r
        db[1] -= b * r
        a = a * (0.5 + e * r)
        b = b * (0.5 - e * r)
    l = a + b
    d = da + db
    z = (l * w) @ l.T
    diff = (d * w) @ l.T
    grad = np.concatenate(
        [diff + diff.transpose(0, 2, 1), l.T[:, :, None] * l.T[:, None, :]], axis=0
    )
    return z, grad


def constrain(p):
    q = p.copy()
    q[:2] = np.clip(q[:2], 1 / 8, 63 / 64)
    s = np.sort(q[2:])[::-1]
    level = max((np.cumsum(s) - 1 + 3.0e-5) / np.arange(1, 4))
    q[2:] = np.maximum(q[2:] - level, 0.0) + 1e-5
    return q


def optimize(data, p):
    ids = g.encode(data)
    freq = np.bincount(ids[:, 0] * 64 + ids[:, 1], minlength=4096).reshape(
        64, 64
    ) / len(data)
    p = constrain(p)

    def value(u):
        z, d = density(u)
        return float((freq * np.log(z)).sum()), (freq / z * d).sum((1, 2))

    score, grad = value(p)
    start = score
    steps = 0
    for _ in range(48):
        dt = 0.5
        for _ in range(20):
            q = constrain(p + dt * grad)
            proposal, deriv = value(q)
            if proposal > score + 1.0e-12:
                p, score, grad = q, proposal, deriv
                steps += 1
                break
            dt /= 2
        else:
            break
    return g.model(p[0], p[1], p[2:]), p, score - start, steps


def comparison(f, t, raw, y):
    ids = g.encode(raw)
    base = g.sign(g.solo(f))
    cross = g.sign(g.matrix(f))
    hit = np.stack([cross[ids[:, 0], ids[:, 1]], cross[ids[:, 1], ids[:, 0]]], 1) == y
    return {
        "exact": g.grade(t, cross, base),
        "sample": [float(hit.mean()), float(hit.all(1).mean())],
        "self_only": g.grade(t, base, base)[:2],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    env = []
    for law in g.WORLDS:
        a = g.truth(law)
        test, y = g.generate(rng, law, 4096)
        y = y * np.where(rng.random((len(y), 1)) < 0.75, 1, -1)
        truth = np.r_[law[0], law[1], g.norm(np.array(law[2]))]
        rows = []
        for n in N:
            x = g.generate(rng, law, n)[0]
            hist, moment, params = g.factors(x)
            start = np.r_[params, moment[0]]
            fit, p, improve, steps = optimize(x, start)
            arms = {
                k: comparison(z, a, test, y)
                for k, z in {"fit": fit, "moment": moment, "hist": hist}.items()
            }

            def error(v, truth=truth):
                return [float(x) for x in np.abs(v - truth)]

            rows.append(
                {
                    "n": n,
                    "delta": improve,
                    "steps": steps,
                    "moment": error(start),
                    "fit": error(p),
                    "arms": arms,
                }
            )
        env.append(rows)
    deleted = [
        [
            [
                sum(
                    e[j]["arms"]["fit"]["exact"][i] - e[j]["arms"]["moment"]["exact"][i]
                    for h, e in enumerate(env)
                    if h != k
                )
                / 3
                for k in range(4)
            ]
            for i in (0, 1)
        ]
        for j in range(2)
    ]
    return {"seed": seed, "env": env, "deleted": deleted}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
