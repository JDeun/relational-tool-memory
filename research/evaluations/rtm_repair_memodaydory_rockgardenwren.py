"""Learn when a real diagnostic matters to a later routing question."""

import json

import numpy as np
import rtm_repair_memodaydory_summitwillowjay as m
from rtm_repair_memodaydory_summitwillowjay import a, g, s, t

SEEDS = range(182901001, 182901005)


def features(w, u, p, rows, q):
    idx = q, np.arange(len(q))
    M, P, Q = rows
    h = P[idx]
    delta = Q[idx] - M * h
    return np.column_stack(
        [
            u,
            u * u,
            w.d,
            abs(w.d),
            M,
            abs(M),
            w.z.q,
            h,
            abs(h),
            delta,
            abs(delta),
            u * abs(delta),
            abs(0.55 + 0.45 * M - 0.5),
            p[0],
            p[1],
            w.z.old.sum(0) / 4,
            w.z.recent.sum(0) / 4,
            q == 0,
            q == 1,
            q == 2,
            np.ones(len(q)),
        ]
    )


def basis(features, proj):
    return np.column_stack([features, np.tanh(features @ proj)])


def train(seed, trained, n=256):
    X = []
    Y = []
    for k in range(8):
        origin = seed + 5000 + 100 * k
        R, _ = g.graph(origin, k)
        task = s.job(origin, k, n)
        st = s.start(task, trained)
        ctx, v, _ = s.finish(task, trained, st, st[4])
        w, act, y = ctx[:3]
        parts = g.project(v, trained[1][2], R)

        def run(record, reply, act=act, parts=parts):
            weights = a.c.weights(
                a.h.channel(record, trained[0], "memory"), np.minimum(act, 2), reply
            )
            return g.vote(a.c.mix(parts, weights))

        diff = np.mean(
            [run(state, y) != run(state, np.zeros_like(y)) for state in (w, t.edit(w))],
            axis=0,
        )
        ok = (act != 3) & (g.local(st, trained, task.size) == 3)
        X.append(features(*st)[ok])
        Y.append(diff[ok])
    X = np.vstack(X)
    proj = np.random.default_rng(seed + 1000).normal(0, 0.5, (X.shape[1], 32))
    V = basis(X, proj)
    read = np.linalg.solve(V.T @ V + np.eye(V.shape[1]), V.T @ np.concatenate(Y))
    return proj, read


def plans(net):
    def choose(seed, trained, state, size):
        orig = m.policies(seed, trained, state, size)
        ids = np.flatnonzero((orig["local"] == 3) & t.active(state[1], size))
        p, read = net
        score = basis(features(*state), p) @ read

        def select(v):
            output = state[4].copy()
            output[ids[np.argsort(v[ids], kind="stable")[: len(ids) // 2]]] = 3
            return output

        return {
            "full": orig["full"],
            "memory": select(score),
            "risk": orig["memory"],
            "typeonly": select(state[1]),
            "random": orig["random"],
        }

    return choose


def batch(seed):
    trained = a.c.fit(seed)
    net = train(seed, trained)
    return [
        list(g.WIDTH),
        [m.trial(seed + 100 * k, k, trained, choose=plans(net)) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
