"""R6959. Separate integer Beta mixtures from the latent intervention replay."""

from math import comb, factorial

import numpy as np
import rtm_repair_agepairs_policy as src
import rtm_repair_canary_verify as replay
import rtm_repair_echo_law as law
import rtm_repair_relaytest_data as data_src
import rtm_repair_relaytest_verify as tickets

io, PINS = src.io, src.PINS
DEST = src.file(6959, "verify")
SWITCH = np.array([0, 1, 3, 4, 5, 7, 8]) / 8
PANEL = (2, 6, 584, 2, 2, 2, 64, 2)


def pair_counts(count):
    """Unnormalized observation counts for same and switched cause pairs."""
    if count.shape != (2, 4, 4, 2) or count.dtype.kind not in "iu" or (count < 0).any():
        raise ValueError("Invalid counts")
    # A previously agreeing receipt turns negative iff the cache leaked.
    observed = count[:, :, 3, ::-1].sum(axis=1)
    if not observed[0].sum() or observed[0].sum() != observed[1].sum():
        raise ValueError("Need equally likely old agreements")
    pairs = np.zeros((2, 3), dtype=np.int64)
    for change, first, a, b in np.ndindex(2, 2, 2, 2):
        # a+b indexes both negative, one of each, then both positive.
        pairs[change, a + b] += int(observed[first, a]) * int(
            observed[first ^ change, b]
        )
    return pairs


def posterior(counts, pairs):
    """Integrate a uniform switch prior by conditioning on hidden change counts."""
    if (
        counts.ndim != 2
        or counts.shape[1] != 3
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or (counts.sum(1) > 32).any()
    ):
        raise ValueError("Bad history triples")
    if (
        pairs.shape != (2, 3)
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or pairs[0].sum() != pairs[1].sum()
    ):
        raise ValueError("Bad observation law")
    values = []
    for row in counts.tolist():
        # Coefficient at j multiplies s**j * (1-s)**(n-j). Work in Python
        # integers until the final division to avoid quadrature and cancellation.
        terms = [1]
        for number, (stay, change) in zip(row, pairs.T.tolist(), strict=True):
            for _ in range(number):
                terms = [
                    a * stay + b * change
                    for a, b in zip([*terms, 0], [0, *terms], strict=True)
                ]
        n = len(terms) - 1
        # The integrated mass is proportional to j! (n-j)!, and a Beta
        # component with j switches has mean (j+1)/(n+2).
        weights = [v * factorial(j) * factorial(n - j) for j, v in enumerate(terms)]
        if not sum(weights):
            raise ValueError("Impossible signal history")
        values.append(
            sum((j + 1) * w for j, w in enumerate(weights)) / ((n + 2) * sum(weights))
        )
    return np.asarray(values)


def mixing(counts, pairs):
    sizes = np.repeat([0, 4, 32], [1, 15, 561])
    if (
        counts.shape != (577, 3)
        or counts.dtype.kind not in "iu"
        or (counts < 0).any()
        or not np.array_equal(counts.sum(1), sizes)
        or len(np.unique(counts, axis=0)) != 577
    ):
        raise ValueError("Incomplete history enumeration")
    # Environment, rule, forecast index.
    weights = np.zeros((7, 5, 584))
    weights[:, 0, 577] = 1.0
    weights[:, 1, 580] = 1.0
    weights[np.arange(7), 4, 577 + np.arange(7)] = 1.0
    base = pairs / pairs.sum(axis=1, keepdims=True)
    for i, s in enumerate(SWITCH):
        p = (1 - s) * base[0] + s * base[1]
        for j, (a, b, c) in enumerate(counts.tolist()):
            n = a + b + c
            if n:
                ways = comb(n, a) * comb(n - a, b)
                weights[i, 2 if n == 4 else 3, j] = (
                    ways * p[0] ** a * p[1] ** b * p[2] ** c
                )
    np.testing.assert_allclose(weights.sum(-1), 1.0, atol=1e-13, rtol=0)
    return weights


def expected(count, choice, side, weights):
    if (
        choice.shape != PANEL
        or not np.isin(choice, [-1, 0, 1]).all()
        or side.shape != (64,)
        or side.dtype.kind not in "iu"
        or not np.isin(side, [0, 1]).all()
    ):
        raise ValueError("Invalid transfer predictions or requested side")
    # Hold the current cause fixed, and swap the old agreement slices only.
    # Average the two equally likely current causes for each transition.
    changed = count.copy()
    changed[:, :, 3] = count[::-1, :, 3]
    mass = np.stack([replay.episodes(x).mean(0) for x in (count, changed)])
    rates = np.zeros((2, 6, 2, 584, 64))
    for order, strong, u in np.ndindex(2, 2, 2):
        role = (side != strong).astype(int)
        a = choice[:, :, :, order, strong, u]
        for t, actual in enumerate(replay.STATES):
            hit = np.where(a == 0, 0.5, a == actual[role, None])
            # Stream one display and one latent target at a time.
            rates += np.einsum("mritz,ez->mreit", hit, mass[:, u, :, t]) / 8
    joint = weights[:, None] * np.stack([1 - SWITCH, SWITCH], axis=1)[:, :, None, None]
    return np.einsum("mreit,seki->mrskt", rates, joint, optimize=True)


def verify(data, count, policy, score):
    side, _ = tickets.requested(data)
    if not np.array_equal(policy["switch"], SWITCH):
        raise ValueError("Unexpected change environments")
    pairs = pair_counts(count)
    counts = policy["counts"]
    weights = mixing(counts, pairs)
    estimate = np.r_[posterior(counts, pairs), SWITCH]
    if (
        policy["estimate"].shape != estimate.shape
        or not np.isfinite(policy["estimate"]).all()
    ):
        raise ValueError("Invalid posterior")
    estimate_error = abs(estimate - policy["estimate"]).max()
    if estimate_error > 1e-12:
        raise ValueError("Beta posterior mismatch")
    rate = expected(count, policy["choice"], side, weights)

    def error(key, values):
        saved = score[key]
        if saved.shape != values.shape or not np.isfinite(saved).all():
            raise ValueError(f"Malformed {key} panel")
        return abs(saved - values)

    rate_error = error("rate", rate)
    mean_error = error("mean", rate.mean(-1))
    worst = max(estimate_error, rate_error.max(), mean_error.max())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Latent transfer replay mismatch")
    return {
        "estimateError": np.asarray(estimate_error),
        "rateError": rate_error.max(-1),
        "meanError": mean_error,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(data_src.DEST, PINS[6948])
    count = io.load(law.DEST, PINS[6926])["count"]
    policy = io.load(src.DEST, PINS[6957])
    score = io.load(src.file(6958, "score"), PINS[6958])
    return {
        "run": 6959,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6948, 6957, 6958)],
        "layout": "Integer Beta mixture validation of posterior means. Reconstruct requests from text. Enumerate current and archived episodes under static and switched causes and integrate simulated pair histories. Checked counts individual ticket rates.",
    }, verify(data, count, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())
