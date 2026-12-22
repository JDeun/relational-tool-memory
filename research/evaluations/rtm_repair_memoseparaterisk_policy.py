"""R7954. Choose a single in-place recheck at identical audit-conditioned budgets."""

import numpy as np
import rtm_repair_memoseparatecheck_policy as parent

io, PINS, src = parent.io, parent.PINS, parent.src
REG = "ed061f9bb720428977f566b7feb4af9cf3cba6f9"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoseparaterisk-{label}.json"


DEST = file(7954, "policy")
RATES = parent.RATES
ERROR = np.array([0, 0.1, 0.25, 0.45])
NAMES = ("impact x reduction", "audit", "impact x risk", "ridge impact x reduction")


def eligible(x, y, i, j, k):
    # If neither source qualifies, the half-split is an unused placeholder.
    a = (i - k) / 14
    b = (j - k) / 14
    both = parent.tickets(x * a, y * b)
    return np.where(
        (a > 0) & (b > 0), both, np.where(a > 0, 2, np.where(b > 0, 0, 1))
    ).astype(np.int8)


def policy(d, z, prior):
    np.testing.assert_array_equal(prior["rates"], RATES)
    np.testing.assert_array_equal(z["rates"], RATES)
    m = z["margins"]
    if m.shape != (2, 3, 64, 2, 2, 2, 17):
        raise ValueError("Unexpected methods")
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    np.testing.assert_array_equal(prior["profile"], profile)
    use = np.maximum(i, j)[:, None] > np.arange(13)
    effect = np.abs(m[..., :1] - m[..., 14:16])
    direct = parent.ridge_effect(d, z["coef"])
    choice = np.ones((2, 169, 13, 64, 2, 2, 2, 4), dtype=np.int8)
    k = np.arange(13).reshape(13, 1, 1, 1, 1)
    for a, r in enumerate(profile):
        left, right = np.moveaxis(effect[:, r], -1, 0)
        past, recent = np.moveaxis(direct[r], -1, 0)
        choice[:, a, ..., 0] = eligible(left[:, None], right[:, None], i[a], j[a], k)
        choice[:, a, ..., 3] = eligible(past, recent, i[a], j[a], k)
        choice[:, a, ..., 1] = np.where(
            use[a][:, None, None, None, None], parent.tickets(i[a], j[a]), 1
        )
        choice[:, a, ..., 2] = np.where(
            use[a][:, None, None, None, None], prior["choice"][:, a, None, ..., 0], 1
        )
    return {
        "choice": choice,
        "use": use,
        "profile": profile,
        "rates": RATES,
        "error": ERROR,
    }


def report():
    return {
        "run": 7954,
        "registration": REG,
        "sources": [PINS[n] for n in (7945, 7948, 7951)],
        "policies": NAMES,
        "layout": "Identical use flag for four policies. Model, i*13+j, k, tool, time, observed versions and policy. Past-slot tickets out of two, one unused if skipped.",
    }, policy(
        io.load(src.DEST, PINS[7945]),
        io.load(src.file(7948, "policy"), PINS[7948]),
        io.load(parent.DEST, PINS[7951]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
