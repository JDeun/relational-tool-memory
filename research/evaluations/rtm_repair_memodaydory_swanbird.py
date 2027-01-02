"""Learn individual persistence and reporting error from paired histories."""

import json

import numpy as np
import rtm_repair_memodaydory_forestplover as f
import rtm_repair_memodaydory_goldenquail as g
import rtm_repair_memodaydory_mistplover as m

SEEDS = range(48901001, 48901004)
LAWS = tuple(np.r_[np.array(a + b) / 32, g.norm(np.array(w))] for a, b, w in m.WORLDS)


def sample(rng, p, n):
    jump = rng.choice((2, 3, 4), p=p[4:], size=n)
    u = rng.choice((-1, 1), (n, 2))
    x = []
    for j in range(7):
        if j:
            u *= np.where(rng.random((n, 2)) < (1 + p[:4:2]) / 2, 1, -1)
            u[jump == j] *= -1
        if j < 6:
            x.append(u * np.where(rng.random((n, 2)) < (1 + p[1:4:2]) / 2, 1, -1))
    return np.stack(x, 2), u * np.where(rng.random((n, 1)) < 0.75, 1, -1)


def density(v, e):
    # Forward differentiation for the three candidate change times.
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
    return a + b, da + db


def score(p, freq):
    l, d = density(*p[:2])
    r, h = density(*p[2:4])
    w = p[4:]
    z = (l * w) @ r.T
    b = freq / z
    u = b @ r
    t = b.T @ l
    grad = np.r_[(d * (u * w)).sum((1, 2)), (h * (t * w)).sum((1, 2)), (u * l).sum(0)]
    return float((freq * np.log(z)).sum()), grad


def minimize_loss(x, p):
    ids = g.encode(x)
    freq = np.bincount(ids[:, 0] * 64 + ids[:, 1], minlength=4096).reshape(
        64, 64
    ) / len(x)
    score0, grad = score(p, freq)
    for _ in range(48):
        dt = 0.5
        for _ in range(20):
            q = p + dt * grad
            q[:2] = np.clip(q[:2], 1 / 8, 63 / 64)
            q[2:] = f.constrain(q[2:])
            s, ds = score(q, freq)
            if s > score0 + 1.0e-12:
                p, score0, grad = q, s, ds
                break
            dt /= 2
        else:
            break
    return p


def fit(x):
    _, u, v = g.factors(x)
    _, joint, _, _ = f.optimize(x, np.r_[v, u[0]])
    moments = [g.factors(x[:, [i, i]])[1:] for i in range(2)]
    p = np.r_[moments[0][1], moments[1][1], (moments[0][0][0] + moments[1][0][0]) / 2]
    return np.r_[joint[:2], joint], p, minimize_loss(x, p)


def exact(p, own=False):
    w = p[4:]
    _, l, d = g.model(*p[:2], w)
    _, r, h = g.model(*p[2:4], w)
    z = (l * w) @ r.T
    if own:
        a = np.broadcast_to((d @ w)[:, None], z.shape)
        b = np.broadcast_to(h @ w, z.shape)
    else:
        a = (d * w) @ r.T
        b = (l * w) @ h.T
    return z, a / 2, b / 2, (d * w) @ h.T


def rule(p, own=False):
    return tuple(g.sign(x) for x in exact(p, own)[1:3])


def evaluate(t, est, base, ids, y):
    z, a, b, c = t
    u, v = est
    one = (z + u * a) / 2
    two = (z + v * b) / 2
    both = (z + u * a + v * b + u * v * c) / 4
    d = u != base[0]
    fix = (one * d).sum()
    lost = ((z - one) * d).sum()
    assert abs(one.sum() - ((z + base[0] * a) / 2).sum() - fix + lost) < 1.0e-9
    hit = np.stack([s[ids[:, 0], ids[:, 1]] for s in est], axis=1) == y
    return {
        "exact": [float(k) for k in (one.sum(), two.sum(), both.sum(), fix, lost)],
        "sample": [
            float(hit[:, 0].mean()),
            float(hit[:, 1].mean()),
            float(hit.all(1).mean()),
        ],
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    env = []
    for p in LAWS:
        x, y = sample(rng, p, 4096)
        ids = g.encode(x)
        t = exact(p)
        rows = []
        for n in (512, 8192):
            raw = sample(rng, p, n)[0]
            joint, mom, est = fit(raw)
            base = rule(est, True)
            methods = {
                "own": base,
                "pooled": rule(joint),
                "moment": rule(mom),
                "fit": rule(est),
                "oracle": rule(p),
            }
            rows.append(
                {
                    "parameters": est.tolist(),
                    "arms": {
                        k: evaluate(t, v, base, ids, y) for k, v in methods.items()
                    },
                }
            )
        env.append(rows)
    return {"seed": seed, "env": env}


def study(seeds=SEEDS):
    return [trial(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
