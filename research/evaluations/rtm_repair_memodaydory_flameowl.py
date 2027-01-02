"""Online hazard inference against fixed policies. No change labels in updates."""

import json

import numpy as np
import rtm_repair_memodaydory_bronzepetrel as b

SEEDS = range(52001001, 52001065)
PAIRS = ((1 / 16, 1 / 16), (1 / 16, 3 / 4), (3 / 4, 3 / 4), (0.8, 0.2))
P = np.asarray(b.P)


def make(seed):
    rng = np.random.default_rng(seed)
    seq = []
    for p in PAIRS:
        w = rng.integers(6)
        r = 0
        data = []
        for t in range(13):
            if t:
                r = int(rng.random() < p[r])
                if r:
                    w = (w + rng.integers(1, 6)) % 6

            def fault(u):
                return (u + rng.choice(3, p=[0.75, 0.125, 0.125])) % 3

            rows = []
            for _ in range(3 if t else 12):
                u, a = rng.integers(3, size=2)
                y = (P[w, a] == fault(u)) ^ (rng.random() < 1 / 8)
                rows.extend((u, a, int(y)))
            v = rng.integers(3)
            j = np.where(P[w] == fault(v))[0][0]
            data.append([r, v, j] + rows)
        seq.append(data)
    return seq


def advance(D, mode, rates):
    z = {}
    pred = 0
    for s, m in D.items():
        a, n = s
        q = {
            "keep": 0,
            "reset": 5 / 6,
            "half": 0.5,
            "pooled": (1 + n[1] + n[3]) / (2 + sum(n)),
            "split": float(list(b.branch(s))[1][1]),
            "known": rates[:, a, None],
        }[mode]
        pred = pred + m.sum(1) * (q if np.isscalar(q) else q[:, 0])
        for (k, c), _ in b.branch(s):
            v = q * (m.sum(1, keepdims=True) - m) / 5 if k else (1 - q) * m
            if mode in ("keep", "reset", "half"):
                key = b.INIT
            elif mode == "known":
                key = (k, b.INIT[1])
            elif mode == "pooled":
                key = (0, (c[0] + c[2], c[1] + c[3], 0, 0))
            else:
                key = (k, c)
            z[key] = z.get(key, 0) + v
    return z, pred


def update(D, obs):
    like = np.ones((len(obs), 6))
    for u, a, y in obs.reshape(len(obs), -1, 3).transpose(1, 2, 0):
        l = np.where(P[:, a].T == u[:, None], 11 / 16, 7 / 32)
        like *= np.where(y[:, None], l, 1 - l)
    den = (sum(D.values()) * like).sum(1, keepdims=True)
    return {s: m * like / den for s, m in D.items()}


def run(mode, rows, rates):
    n = len(rates)
    D = {b.INIT: np.ones((n, 6)) / 6}
    metrics = np.zeros((n, 3))
    for t, x in enumerate(rows):
        if t:
            D, pred = advance(D, mode, rates)
        D = update(D, x[:, 3:])
        if not t:
            continue
        r, v, j = x[:, :3].T
        mass = sum(D.values())
        assert np.allclose(mass.sum(1), 1)
        post = 0.125 + 0.625 * (
            (P[None, :, :] == v[:, None, None]) * mass[:, :, None]
        ).sum(1)
        truth = np.arange(3)[None, :] == j[:, None]
        metrics[:, 0] += (pred - r) ** 2
        metrics[:, 1] += ((post > 0.5 + 1e-12) == truth).sum(1)
        metrics[:, 2] += np.round(post, 12).argmax(1) == j
    return metrics.reshape(-1, 4, 3)


def study(seeds=SEEDS):
    worlds = [w for s in seeds for w in make(s)]
    rows = [np.array(t) for t in zip(*worlds, strict=True)]
    rates = np.tile(PAIRS, (len(seeds), 1))
    return {
        mode: run(mode, rows, rates).round(10).tolist()
        for mode in ("keep", "reset", "half", "pooled", "split", "known")
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
