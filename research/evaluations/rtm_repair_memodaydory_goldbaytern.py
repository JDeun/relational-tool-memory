"""Fit on all interventions after cross-scoring two predictive halves."""

import json

import numpy as np
import rtm_repair_memodaydory_greyshorehawk as f
from rtm_repair_memodaydory_greyshorehawk import p
from rtm_repair_memodaydory_pineduskfinch import a, d

SEEDS = range(202301001, 202301005)


def refit(R, F, obs, col):
    left = tuple(t[:192] for t in obs)
    right = tuple(t[192:] for t in obs)
    A = f.hypotheses(R, left, col)
    B = f.hypotheses(R, right, col)
    u = f.weigh(R, A, right)
    v = f.weigh(R, B, left)
    # Two half-scores share events. Use their geometric mean as a predictive weight.
    q = np.sqrt(u * v)
    w = q / q.sum()
    H = f.hypotheses(R, obs, col)
    return (
        f.project(H, F, w),
        f.project(A, F, u),
        f.project(H, F, np.eye(6)[4]),
        f.project(H, F, np.eye(6)[5]),
        w,
        u,
        v,
    )


def prepare(seed, k, history):
    R, F, law, ask, score = f.site(seed, k)
    obs = p.collect(seed, R, ask)
    z, prev, base, odd, w, u, v = refit(R, F, obs, history[0])
    bundle, info, audit = p.pack(R, F, law, history, score, z, prev, base)
    bundle[-1].update(reference=p.route(*p.branches(R, history), odd))
    info["trust"] = [int(w.argmax() == j) for j in range(6)] + [
        int(u.argmax() != v.argmax()),
        int(u.argmax() != w.argmax()),
        round(1.0e6 * w[0]),
    ]
    return bundle, info, audit


def trial(seed, k, trained, n=256):
    return p.i.study_one(seed, k, trained, n, prepare, 0.45)


def batch(seed):
    trained = a.c.fit(seed + 50)
    return [list(d.WIDTH), [trial(seed + 100 * k, k, trained) for k in range(8)]]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
