"""R7387. Fit two safe probability tables without ever using model outputs."""

import numpy as np
import rtm_repair_forwardguard_policy as prior
from rtm_repair_forwardrisk_lp import solve

io, PINS = prior.io, prior.PINS
REG = "710d83812b359eb83fc3e2d25453e3787a2bed24"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-forwardrisk-{label}.json"


DEST = file(7387, "policy")


def calibrate():
    base = prior.environments()
    p, _, e = base.T
    return np.vstack(
        [base, *[np.column_stack((p, (1 - p) * t, e)) for t in (0, 2 / 3)]]
    )


def optimize(env):
    p, b, e = env.T
    gain = prior.law(env) * (b * (1 - e) - p * e)[:, None]
    c = gain[:12].mean(0)
    a = np.vstack((-gain, np.eye(136)))
    limit = np.r_[np.full(len(env), 0.005), np.ones(136)]
    x, dual = solve(c, a, limit)
    return np.clip(x, 0, 1), dual, c, a, limit


def plans(allow):
    env = calibrate()
    simple, u, c, _, _ = optimize(env[:12])
    robust, v, c2, a, limit = optimize(env)
    np.testing.assert_allclose(c, c2, atol=1e-15, rtol=0)
    policy = np.stack((allow[:, 1], simple, robust, allow[:, 0]), 1)
    return {
        "env": env,
        "policy": policy,
        "dual12": u,
        "dual36": v,
        "objective": c,
        "matrix": a,
        "rhs": limit,
    }


def report():
    g = io.load(prior.DEST, PINS[7384])
    return {
        "run": 7387,
        "registration": REG,
        "sources": [PINS[7384]],
        "layout": "Policy by peer bin and R7351, LP12, LP36 and Bayes. Same objective, rows of negative expected gain followed by identity upper bounds. LP12 drops rows 12:36.",
    }, plans(g["allow"])


if __name__ == "__main__":
    io.save(DEST, *report())
