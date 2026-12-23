"""R9004. Compare own-vote protection, global shrinkage, and a Bayesian mixture."""

import numpy as np
import rtm_repair_memodaypriority_data as orig
import rtm_repair_memodayvetopeer_data as data
from rtm_repair_memodaymigration_policy import BITS, posterior
from rtm_repair_memodaypriority_fit import features, signals


def controls(h, actions, y, rate):
    count = ((h[..., None, :] > 0) == BITS).sum(-1)

    def mass(r):
        return 0.5 * (
            r**count * (1 - r) ** (8 - count) + (1 - r) ** count * r ** (8 - count)
        )

    def estimate(prior):
        return posterior(prior, actions, y[..., 1] == y[..., 2])

    prior = sum(mass(r) for r in orig.RATES) / 3
    return np.stack(
        [estimate(prior), estimate(mass(rate)), estimate(mass(0.9))], axis=1
    )


def decide(obs, w):
    a = obs["actions"]
    y = obs["observed"]
    h, v = signals(obs["history"], a, y)
    x = features(h, v)

    def estimate(weights):
        return 1 / (1 + np.exp(-(x @ weights)))

    learned = estimate(w)
    off = estimate(w * [1, 0])
    asked = v != 0
    np.testing.assert_array_equal(asked, np.broadcast_to(asked[0], asked.shape))
    protect = np.where(asked, off, learned)
    shrink = estimate(w * [1, 0.5])
    direct = np.stack(
        [controls(h[r], a, y[r], rate) for r, rate in enumerate(orig.RATES)]
    )
    prob = np.concatenate(
        [np.stack([learned, off, protect, shrink], axis=2), direct], axis=2
    )
    return {"prob": prob.reshape(3, -1, 7, 64), "asked": asked[0].reshape(-1, 64)}


def report():
    return {
        "run": 9004,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8999, 9003)],
        "arms": data.ARMS,
        "layout": "Three reliabilities by held-out world by arm by source. Direct mixture marginalizes the reliability before conditioning on observed replies.",
    }, decide(data.read(9003), orig.read(8999)["params"])


if __name__ == "__main__":
    data.io.save(data.file(9004, "policy"), *report())
