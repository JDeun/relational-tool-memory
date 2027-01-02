"""R7518. Estimate source reliability on R7478 and freeze a cost-sensitive gate."""

import numpy as np
import rtm_repair_memobind_data as legacy
import rtm_repair_memobranch_data as src

io, PINS = src.io, src.PINS
REG = "165120178955d0bfa07b61288bfadd765c11c071"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoabstain-{label}.json"


DEST = file(7518, "policy")


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -x))


def fit(t):
    if t.shape != (32, 2) or not np.isfinite(t).all():
        raise ValueError("Expected paired historical questions")
    signed = t.astype(float) * [1, -1]

    # The derivative of the penalized negative log likelihood is increasing.
    def grad(x):
        return x - (signed * sigmoid(-x * signed)).sum()

    lo, hi = 0.0, 16.0
    if grad(lo) >= 0:
        return lo
    if grad(hi) <= 0:
        return hi
    for _ in range(65):
        mid = (lo + hi) / 2
        if grad(mid) > 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def gates(historical, questions, owner):
    if (
        historical.shape != (2, 32, 2, 2)
        or questions.shape != historical.shape
        or owner.shape != (32, 2, 2)
        or not np.isin(owner, [-1, 1]).all()
        or not np.isfinite(questions).all()
    ):
        raise ValueError("Unexpected alias questions")
    slope = np.array([[fit(row[:, l]) for l in (0, 1)] for row in historical])
    prob = sigmoid(
        slope[:, None, :, None, None]
        * questions[:, :, :, None, :]
        * owner[None, ..., None]
    )
    return slope, prob, prob * 0.75 > 0.5


def policy(old, x):
    slope, prob, use = gates(old["requested"], x["questions"][..., 1], x["parsed"])
    follow = x["gates"][..., 2]
    if (use & ~follow).any():
        raise ValueError("Selected an unrequested source")
    return {
        "slope": slope,
        "prob": prob,
        "use": use,
        "follow": follow,
        "read": x["paths"][..., [0, 4, 5]],
    }


def report():
    old = io.load(legacy.file(7478, "policy"), PINS[7478])
    x = io.load(src.file(7506, "policy"), PINS[7506])
    return {
        "run": 7518,
        "registration": REG,
        "sources": [PINS[n] for n in (7478, 7492, 7506)],
        "layout": "Estimate the alias slope on R7478. Assume 0.75 accuracy on function cases from R7492. No new-panel outcome used to fit the confidence rule.",
    }, policy(old, x)


if __name__ == "__main__":
    io.save(DEST, *report())
