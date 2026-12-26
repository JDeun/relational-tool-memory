"""R6459. Sign symmetry and the size of the reversal-invariant logit component."""

import numpy as np
import rtm_repair_odd_policy as policy

io = policy.io
PINS = policy.PINS
DEST = policy.file(6459, "response")


def average(x, flags):
    y = x.reshape(*x.shape[:-1], 2, 512, 4)
    group = flags.reshape(2, 512, 4)
    # Retain the ticket and group axes for separate diagnostics.
    return np.stack([(y * m).mean((-1, -2)) * 2 for m in (group, ~group)], -1)


def invariant(x):
    opposite = x.reshape(*x.shape[:-1], -1, 4)[..., ::-1].reshape(x.shape)
    return (1.0 + x * opposite) / 2


def report():
    p = io.load(policy.DEST, PINS[6457])
    methods = (0, policy.PRIMARY, 32)
    same = average(invariant(p["choice"][:, :, methods]), p["agree"])
    even = average(abs(p["even"]), p["agree"])
    odd = average(abs(p["odd"]), p["agree"])
    dominance = average(abs(p["even"]) > abs(p["odd"]), p["agree"])
    tie = average(abs(p["even"]) == abs(p["odd"]), p["agree"])
    np.testing.assert_allclose(same[:, :, 0], dominance + 0.5 * tie, atol=1e-12, rtol=0)
    return {
        "run": 6459,
        "registration": policy.REG,
        "source": PINS[6457],
        "methods": methods,
        "layout": "By model, seed, optionally method, ticket, population, agreement/conflict. Equal selections under reversal allow independent tie-breaking. Absolute even/odd components are in model-specific logit units.",
    }, {"same": same, "even": even, "odd": odd, "dominance": dominance, "tie": tie}


if __name__ == "__main__":
    io.save(DEST, *report())
