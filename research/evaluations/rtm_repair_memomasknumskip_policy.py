"""R7909. Select zero or one recheck using intervention costs from prior tools."""

import numpy as np
import rtm_repair_memomasknum_data as src
import rtm_repair_memoprecise_data as old
import rtm_repair_memopreciseaudit_policy as audit

io, PINS = src.io, src.PINS
REG = "bd23b0aa593ff20946c4e4fec038e2b678a0ddd3"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomasknumskip-{label}.json"


DEST = file(7909, "policy")
NAMES = ("skip by cost", *audit.NAMES[:5])


def estimate(v):
    if v.shape != (2, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Expected R7885 votes")

    def endpoint(e):
        return np.mean(
            [(1 + (1 - 2 * t) * v[:, :, :, t ^ e, t, 5]) / 2 for t in range(2)]
        )

    c, d = endpoint(0), endpoint(1)
    return np.array([c - d, c + d - 1])


def schedule(cost):
    a, b = cost
    i, j, k = np.indices((13, 13, 13)).reshape(3, -1)
    current = a * i + b * j
    # Accepted answers are always last. The earlier slot then holds the other value.
    first = a * j + b * k
    second = a * i + b * k
    ask = np.minimum(first, second) < current
    route = np.zeros((len(i), 3, 2))
    route[:, 0, 0] = ~ask
    route[:, 1, 1] = ask * (0.5 + 0.5 * np.sign(second - first))
    route[:, 2, 0] = ask * (0.5 + 0.5 * np.sign(first - second))
    return route


def policy(previous, base):
    cost = estimate(previous["vote"])
    table = schedule(cost)
    earlier, later = audit.RATES.T
    mass = np.einsum(
        "ia,ja,kb->abijk",
        audit.law(12, earlier),
        audit.law(12, later),
        audit.law(12, audit.ERROR),
    )
    optimized = (mass.reshape(20, -1) @ table.reshape(len(table), 6)).reshape(
        5, 4, 1, 3, 2
    )
    action = np.concatenate((optimized, base["action"][:, :, :5]), axis=2)
    np.testing.assert_allclose(action.sum((-1, -2)), 1, rtol=0, atol=1e-12)
    return {"cost": cost, "action": action, "rates": audit.RATES, "error": audit.ERROR}


def report():
    d = io.load(old.file(7885, "policy"), PINS[7885])
    x = io.load(audit.DEST, PINS[7894])
    return {
        "run": 7909,
        "registration": REG,
        "sources": [PINS[7885], PINS[7894]],
        "policies": NAMES,
        "layout": "Common coefficients estimated on prior tools only. Old source rates, recheck error, rule, replacement, swap. No change in chronology without actual recheck in the primary rule.",
    }, policy(d, x)


if __name__ == "__main__":
    io.save(DEST, *report())
