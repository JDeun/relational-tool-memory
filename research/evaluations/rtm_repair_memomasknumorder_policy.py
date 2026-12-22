"""R7906. Separate reliability order from rechecking the chosen source."""

import numpy as np
import rtm_repair_memomasknum_data as src
import rtm_repair_memopreciseaudit_policy as previous

io, PINS = src.io, src.PINS
REG = "1cbadcd7866f0e8d9b817f7562cb2b1b66db8c16"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomasknumorder-{label}.json"


DEST = file(7906, "policy")
NAMES = (*previous.NAMES, "ignore reliability order")
RATES, ERROR = previous.RATES, previous.ERROR


def policy(base):
    np.testing.assert_array_equal(base["rates"], RATES)
    np.testing.assert_array_equal(base["error"], ERROR)
    if base["action"].shape != (5, 4, 6, 3, 2):
        raise ValueError("Wrong source policies")
    # The ignored reply and its audit have no effect on these two positions.
    i, j = np.indices((13, 13))
    rev = 0.5 + 0.5 * np.sign(j - i)
    prob = np.einsum(
        "ia,ja,ij->a", previous.law(12, RATES[:, 0]), previous.law(12, RATES[:, 1]), rev
    )
    extra = np.zeros((5, 4, 1, 3, 2))
    extra[:, :, 0, 0, 0] = 1 - prob[:, None]
    extra[:, :, 0, 0, 1] = prob[:, None]
    result = np.concatenate((base["action"], extra), axis=2)
    np.testing.assert_allclose(result.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    return {"action": result, "rates": RATES, "error": ERROR}


def report():
    return {
        "run": 7906,
        "registration": REG,
        "sources": [PINS[7894]],
        "policies": NAMES,
        "layout": "Five old rate pairs by four verification rates, policy, replacement, swap. Arm six uses only audits of the original sources.",
    }, policy(io.load(previous.DEST, PINS[7894]))


if __name__ == "__main__":
    io.save(DEST, *report())
