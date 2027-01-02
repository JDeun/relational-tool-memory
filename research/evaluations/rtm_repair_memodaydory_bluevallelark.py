"""Choose between an input change and a second, separately calibrated sensor."""

import json

import numpy as np
import rtm_repair_memodaydory_cedarisleauk as current
from rtm_repair_memodaydory_willowdawntern import stream

SEEDS = range(206701001, 206701005)


def learn(seed):
    rng = stream(seed + 50, 22)
    latent = rng.integers(2, size=8192)
    f = latent ^ (rng.random(len(latent)) < 0.2)
    b = latent ^ (rng.random(len(latent)) < 0.2)
    return float(
        np.clip(
            (1 + np.sqrt(max(0.0, 2.0 * (f == b).mean() - 1.0))) * 0.5, 0.501, 0.999
        )
    )


def switch(seed, typ, flag, ans, regime):
    # Both input settings and the replayable second sensor are established before dispatch.
    port = current.fixed(seed, typ, flag, ans, regime)
    b = typ ^ (stream(seed, 21).random(len(flag)) < 0.2)

    def ask(idx, action):
        assert np.isin(action, (0, 1)).all()
        out = np.empty(len(idx), bool)
        read0 = idx[action == 0]
        out[action == 0] = port(read0, 1 - flag[read0]) != ans[read0]
        out[action == 1] = b[idx[action == 1]]
        return out

    return ask


def audit(x, idx, action):
    return x.task.port(idx, action)


def branches(u, r):
    p = r * u + (1 - r) * (1 - u)
    return p, u * (1 - r) / (1 - p), u * r / p


def predict(rate):
    def choose(x, kind, u):
        return [*current.prior(x, kind, u), branches(u, rate)]

    return choose


def trial(seed, k, trained, rate, n=256, chooser=current.rel.choose, tape=None):
    return current.run(seed, k, trained, n, switch, predict(rate), audit, chooser, tape)


def batch(seed):
    trained = current.a.c.fit(seed + 50)
    rate = learn(seed)
    return [
        list(current.d.WIDTH),
        [trial(seed + 100 * k, k, trained, rate) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
