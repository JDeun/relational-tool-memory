"""R6932. Audit one-check timing by splitting predictions into bias and signal."""

import numpy as np
import rtm_repair_echo_data as old
import rtm_repair_echo_verify as echo
import rtm_repair_echotime_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6932, "verify")
SHAPE = (2, 5, 2, 2, 2, 64)
START = np.repeat(np.arange(8), [9] + [2] * 7)
PROBE = np.r_[np.arange(1, 10), np.tile([8, 9], 7)]


def moments():
    """Return E[Y] and the observable E[YZ] for every probe and target time."""
    law = echo.analytic()
    mu = law["mu"]
    z = law["mass"][:, :, 1] - law["mass"][:, :, 0]
    joint = law["first"][:, :, 1] - law["first"][:, :, 0]
    # With equal priors an unchanged cause adds a covariance term
    # to the product of means. A flipped cause subtracts that term.
    product = np.outer(mu.mean(0), z.mean(0))
    cov = np.outer(mu[0] - mu[1], z[0] - z[1]) / 4
    cross = np.zeros((2, 8, 23, 8))
    for a, (start, k) in enumerate(zip(START, PROBE, strict=True)):
        cross[:, :, a, start] = joint[:, k].mean(0)[:, None]
        for t in range(start + 1, 8):
            switch = np.arange(8)
            sign = np.where((start <= switch) & (switch < t), -1, 1)
            cross[:, :, a, t] = product[:, k, None] + cov[:, k, None] * sign
    return mu.mean(0), cross


def validate(weak, policy):
    belief, index = policy["belief"], policy["index"]
    if (
        weak.shape != SHAPE
        or not ((weak >= 0) & (weak <= 1)).all()
        or not np.array_equal(belief, np.unique(weak))
        or index.shape != SHAPE
        or index.dtype.kind not in "iu"
        or (index < 0).any()
        or (index >= belief.size).any()
        or not np.array_equal(belief[index], weak)
    ):
        raise ValueError("Incorrect semantic lookup")
    for key, tail in (
        ("mass", (23,)),
        ("signed", (23, 8, 2)),
        ("prior", (8,)),
        ("value", ()),
    ):
        x = policy[key]
        if x.shape != (len(belief), 4, *tail) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {key} panel")
    mass, v, prior = policy["mass"], policy["signed"], policy["prior"]
    for x in (mass, prior):
        if x.min() < -1e-12 or abs(x.sum(-1) - 1).max() > 1e-12:
            raise ValueError("Infeasible distribution")
    if (
        abs(prior[:, 0] - np.eye(8)[-1]).max() > 1e-12
        or abs(prior[:, 1] - 0.125).max() > 1e-12
        or abs(mass[:, 2, 9:]).max() > 1e-12
        or (abs(v) - mass[..., None, None]).max() > 1e-12
    ):
        raise ValueError("Invalid prior, probe or signed policy")
    early = np.arange(8) < START[:, None]
    if abs(v[..., 0] - v[..., 1])[:, :, early].max() > 1e-12:
        raise ValueError("Prediction depends on an unavailable signal")


def certificate(policy):
    mu, cross = moments()
    v = policy["signed"]
    # A binary response to Z is b+d*Z. The maximum signed agreement
    # at a given time is the larger absolute moment, E[Y] or E[YZ].
    bias = v.mean(-1)
    signal = (v[..., 1] - v[..., 0]) / 2
    payoff = (
        0.5
        + (
            bias.sum((-1, -2))[..., None, None] * mu[:, None]
            + np.einsum("nmat,rsat->nmrs", signal, cross)
        )
        / 16
    )
    weak = policy["belief"]
    weights = np.stack([1 - weak, weak], axis=1)
    by_switch = np.einsum("nr,nmrs->nms", weights, payoff)
    lower = by_switch.min(-1)
    prior = policy["prior"]
    mixed_cross = np.einsum("nms,nr,rsat->nmat", prior, weights, cross, optimize=True)
    best = (
        0.5
        + np.maximum(abs(weights @ mu)[:, None, None, None], abs(mixed_cross)).sum(-1)
        / 16
    )
    upper = best.max(-1)
    upper[:, 2] = best[:, 2, :9].max(-1)
    achieved = (by_switch * prior).sum(-1)
    achieved[:, 2:] = lower[:, 2:]
    return payoff, lower, upper, upper - achieved


def verify(weak, side, policy, score):
    validate(weak, policy)
    if (
        side.shape != (64,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, [0, 1]).all()
        or not np.array_equal(side, score["side"])
    ):
        raise ValueError("Stored requested side mismatch")
    payoff, lower, upper, gap = certificate(policy)
    role = (side != np.arange(2)[:, None, None]).astype(int)
    replay = payoff.transpose(0, 2, 1, 3)[policy["index"], role]
    actual = score["rate"]
    if replay.shape != actual.shape or not np.isfinite(actual).all():
        raise ValueError("Incomplete score panel")
    rate_error = abs(replay - actual).max(axis=(2, 3, 4, 5))
    value_error = abs(lower - policy["value"])
    if max(value_error.max(), rate_error.max()) > 1e-12 or abs(gap).max() > 1e-10:
        raise ValueError("Timing guarantee, optimality or replay mismatch")
    return {
        "lower": lower,
        "upper": upper,
        "gap": gap,
        "valueError": value_error,
        "rateError": rate_error,
        "maxError": np.asarray(max(value_error.max(), rate_error.max())),
        "maxGap": np.asarray(abs(gap).max()),
        "checked": np.asarray(replay.size),
        "passed": np.asarray(True),
    }


def report():
    weak = io.load(old.file(6927, "policy"), PINS[6927])["weak"]
    side = io.load(old.file(6928, "score"), PINS[6928])["side"]
    policy = io.load(src.DEST, PINS[6930])
    score = io.load(src.file(6931, "score"), PINS[6931])
    return {
        "run": 6932,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6927, 6928, 6930, 6931)],
        "layout": "Lower is the worst switch at each estimated request probability. Upper and gap refer to prior averages for stable and uniform and minimax guarantees for early and timed. Rate errors use the actual requested tool. Checked counts rate entries only.",
    }, verify(weak, side, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
