"""R7912. Separate the value of recent audits from the cost of rechecking."""

import numpy as np
import rtm_repair_memomasknumskip_policy as parent
import rtm_repair_memoprecisedrift_policy as forecast
from rtm_repair_memoreviseorder_policy import law

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "0e249f56fe9c2fd574fca343ebef50e2222e273b"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomasknumshift-{label}.json"


DEST = file(7912, "policy")
NAMES = ("mixture", "pooled", "recent", "average", "ignore", "always last")
RATES, ERROR = parent.audit.RATES, parent.audit.ERROR


def allocated(i, j, estimate, cost):
    a, b = cost
    if not 0 < a <= b:
        raise ValueError("Threshold requires positive ordered costs")
    # Convert a posterior mean back to units of a 12-item audit. Stable
    # and shifted histories never enter the decision, only their counts do.
    cutoff = j + (a / b) * np.maximum(i - j, 0)
    accept = 14 * estimate - 1 < cutoff - 1e-12
    earlier = 0.5 + 0.5 * np.sign(i - j)
    return accept, earlier


def policy(base):
    cost = base["cost"]
    i, j, k = np.indices((13, 13, 13)).reshape(3, -1)
    use, share = allocated(i, j, (k + 1) / 14, cost)
    raw = parent.schedule(cost)
    np.testing.assert_array_equal(raw[:, 0, 0], ~use)
    np.testing.assert_array_equal(raw[:, 1, 1], share * use)
    i, j, u, v = np.indices((13, 13, 9, 5)).reshape(4, -1)
    f = np.array([forecast.estimates(s, t) for s, t in np.ndindex(9, 5)]).reshape(
        9, 5, 4
    )
    a, b = RATES.T
    common = law(12, a)[i] * law(12, b)[j]
    old = np.stack([law(8, r)[u] for r in (ERROR, 0.45 - ERROR)])
    mass = (old * law(4, ERROR)[v])[:, :, None, :] * common[None, :, :, None]
    accept, share = allocated(i[:, None], j[:, None], f[u, v], cost)
    choices = np.column_stack((accept, np.zeros(len(i)), np.ones(len(i))))
    table = np.zeros((len(i), 6, 3, 2))
    table[:, :, 0, 0] = 1 - choices
    table[:, :, 1, 1] = choices * share
    table[:, :, 2, 0] = choices * (1 - share)
    action = np.einsum("snij,npab->sijpab", mass, table, optimize=True)
    np.testing.assert_allclose(action.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        action[0, :, :, 1], base["action"][:, :, 0], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        action[0, :, :, 2], action[1, :, :, 2], rtol=0, atol=1e-12
    )
    return {"action": action, "rates": RATES, "error": ERROR}


def report():
    base = io.load(parent.DEST, PINS[7909])
    return {
        "run": 7912,
        "registration": REG,
        "sources": [PINS[7909], PINS[7897]],
        "policies": NAMES,
        "layout": "Earlier recheck history stable or reversed, original error pair, current recheck error, rule, replacement and swap. All accepted replies most recent.",
    }, policy(base)


if __name__ == "__main__":
    io.save(DEST, *report())
