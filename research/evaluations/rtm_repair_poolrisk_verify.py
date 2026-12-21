"""R6865. Audit blind support purchases and forecasts using integer likelihoods."""

from fractions import Fraction

import numpy as np

TOL = 1e-12
SCALE = 104


def laws(history):
    """Numerators on a common denominator for 24 past transitions."""
    if (
        history.shape != (2, 256, 24, 24)
        or history.dtype != np.uint8
        or history.max() > 3
    ):
        raise ValueError("Expected 24 two-bit transitions per task")
    counts = np.stack([(history == code).sum(-1) for code in range(4)], axis=-1)
    p = 4 * counts + 2
    # Each state receives half the probability of each Hamming neighbor.
    even = (p[..., 0] + p[..., 3]) // 2
    odd = (p[..., 1] + p[..., 2]) // 2
    return p, np.stack((odd, even, even, odd), axis=-1)


def purchases(p, q):
    """Rank the 16 support tasks using exact divergences rounded to 12 places."""

    def score(a, b):
        distance = sum(
            Fraction((int(x) - int(y)) ** 2, SCALE * int(x + y))
            for x, y in zip(a, b, strict=True)
        )
        return round(distance * 10**12)

    selected = np.zeros((*p.shape[:-2], 3, 16, 2), dtype=bool)
    selected[..., 1, :8, :] = True
    for index in np.ndindex(*p.shape[:-2]):
        rows = p[index]
        scores = [score(a, b) for a, b in zip(rows, q[index], strict=True)]
        first = sorted(range(16), key=lambda k: (-scores[k], k))[:8]
        selected[index][0, first, :] = True
    # Integer gaps of either marginal are spaced more than the tie tolerance.
    left = abs(2 * (p[..., 0] + p[..., 1]) - SCALE)
    right = abs(2 * (p[..., 0] + p[..., 2]) - SCALE)
    selected[..., 2, :, 0] = left >= right
    selected[..., 2, :, 1] = left < right
    return selected


def posterior(p, q, receipt, *, include_weights=False):
    """Sum the 33 likelihood products exactly before rounding the final mean."""

    def marginal(law):
        # Select the row and column for each observed bit. The third index
        # of each dimension gives the sum if that bit was never purchased.
        joint = law.reshape(*law.shape[:-1], 2, 2)
        rows = np.concatenate((joint, joint.sum(-2, keepdims=True)), axis=-2)
        totals = np.concatenate((rows, rows.sum(-1, keepdims=True)), axis=-1)
        left, right = np.moveaxis(receipt, -1, 0)
        index = 3 * (left % 3) + (right % 3)
        values = totals.reshape(*law.shape[:-2], 1, law.shape[-2], 9)
        return np.take_along_axis(values, index[..., None], axis=-1)[..., 0]

    a, b = marginal(p), marginal(q)
    # Uniform grid points have odd numerators over 66. Unobserved tasks
    # contribute the same factor 66*104 to every likelihood. Python integers
    # preserve products of all 16 factors, even when every answer is rare.
    normalizer = np.zeros(a.shape[:-1], dtype=object)
    weighted = np.zeros_like(normalizer)
    raw = []
    for k in range(1, 66, 2):
        likelihood = ((66 - k) * a + k * b).astype(object).prod(-1)
        normalizer += likelihood
        weighted += k * likelihood
        if include_weights:
            raw.append(likelihood)
    mean = (weighted / (66 * normalizer)).astype(np.float64)
    if include_weights:
        weights = np.stack(raw, axis=-1) / normalizer[..., None]
        return mean, weights.astype(np.float64)
    return mean


def forecasts(p, q, ticket, probability, rho):
    def gap(law, keep, flip):
        positive = np.take_along_axis(law, flip[..., None], axis=-1)
        negative = np.take_along_axis(law, keep[..., None], axis=-1)
        return (positive - negative)[..., 0][:, :, None, :]

    if (
        ticket.shape != (2, 256, 8)
        or ticket.dtype.kind not in "iu"
        or ticket.min() < 0
        or ticket.max() >= 48
        or probability.shape != (2, 6, 48)
        or not np.isfinite(probability).all()
        or probability.min() < 0
        or probability.max() > 1
    ):
        raise ValueError("Invalid held-out prompt or priority probability")
    fixed = np.broadcast_to(np.arange(5) / 4, (*rho.shape[:-1], 5))
    mix = np.concatenate((rho, fixed), axis=-1)[..., None]
    probe = np.empty((2, 256, 2, 8), np.uint8)
    answers = np.empty((2, 256, 2, 8, 8, 2), np.uint8)
    for model in range(2):
        right = probability[model, 0][ticket] < 0.5 - TOL
        probe[:, :, model] = right
        for observed in range(2):
            # Compare the two compatible states for each possible probe reply.
            keep = np.where(right, observed, 2 * observed)
            flip = keep + np.where(right, 2, 1)

            delta = (1 - mix) * gap(p, keep, flip) + mix * gap(q, keep, flip)
            answers[:, :, model, :, :, observed] = delta > TOL * SCALE
    return probe, answers


def verify(data, design, policy, probability):
    p, q = laws(data["history"])
    if "family" in data:
        group = data["family"]
        if (
            group.shape != (2, 256, 24)
            or not (np.sort(group, axis=-1) == np.repeat(np.arange(6), 4)).all()
            or (group[..., :16, None] == group[..., None, 16:]).any()
        ):
            raise ValueError("Support and target tools must be disjoint")
    for key, numerator in (("p", p), ("q", q)):
        if key in design:
            np.testing.assert_allclose(design[key], numerator / SCALE, atol=TOL, rtol=0)
    buy = purchases(p[..., :16, :], q[..., :16, :])
    if design["select"].dtype != bool or not np.array_equal(design["select"], buy):
        raise ValueError("Support purchase differs from registered design")
    receipt = policy["receipt"]
    if (
        receipt.shape != buy.shape
        or receipt.dtype != np.int8
        or not np.isin(receipt, [-1, 0, 1]).all()
        or not np.array_equal(receipt != -1, buy)
        or ((receipt == 0).any(2) & (receipt == 1).any(2)).any()
    ):
        raise ValueError("Inconsistent or unpurchased support response")
    rho, weights = posterior(
        p[..., :16, :], q[..., :16, :], receipt, include_weights=True
    )
    if "posterior" in policy:
        np.testing.assert_allclose(policy["posterior"], weights, atol=TOL, rtol=0)
    if (
        policy["rho"].shape != rho.shape
        or policy["rho"].dtype != np.float64
        or not np.isfinite(policy["rho"]).all()
    ):
        raise ValueError("Invalid posterior array")
    error = abs(policy["rho"] - rho)
    if error.max() > TOL:
        raise ValueError("Posterior differs from exact support likelihood")
    probe, answers = forecasts(
        p[..., 16:, :], q[..., 16:, :], data["ticket"], probability, rho
    )
    for name, values in (("probe", probe), ("answers", answers)):
        if not np.array_equal(policy[name], values):
            raise ValueError(f"Misaligned or incorrect {name}")
    if "restored" in policy:
        if not np.array_equal(policy["restored"], True):
            raise ValueError("Failed receipt restoration")
        changed = receipt.copy()
        first = buy[:, :, 0, :, 0].argmax(-1)
        np.testing.assert_array_equal(policy["errorRow"], first)
        toggle = np.arange(16) == first[..., None]
        changed[:, :, 0, :, 0] ^= toggle
        wrong = posterior(p[..., :16, :], q[..., :16, :], changed)
        np.testing.assert_allclose(policy["wrongRho"], wrong[..., 0], atol=TOL, rtol=0)
        _, bad = forecasts(
            p[..., 16:, :], q[..., 16:, :], data["ticket"], probability, wrong
        )
        np.testing.assert_array_equal(policy["wrongAnswers"], bad[:, :, :, 0])
    return {
        "passed": np.asarray(True),
        "maxError": np.asarray(error.max()),
        "posteriorError": error.max(1),
        "checked": np.asarray(
            [buy.size, int(buy.sum()), rho.size, probe.size, answers.size]
        ),
    }


def report():
    import rtm_repair_pairwrite_data as prior
    import rtm_repair_poolrisk_data as src

    data = src.io.load(src.DEST, src.PINS[6862])
    design = src.io.load(src.file(6863, "design"), src.PINS[6863])
    policy = src.io.load(src.file(6864, "policy"), src.PINS[6864])
    probability = src.io.load(prior.file(6847, "policy"), src.PINS[6847])["probability"]
    return {
        "run": 6865,
        "registration": src.REG,
        "sources": [src.PINS[k] for k in (6847, 6862, 6863, 6864)],
        "freeze": src.PINS[6864],
        "layout": (
            "Maximum posterior error by panel and support strategy. Checked counts "
            "purchase decisions, paid bits, posterior means, target probes and "
            "contingent answers. No current target outcomes used."
        ),
    }, verify(data, design, policy, probability)


if __name__ == "__main__":
    import rtm_repair_poolrisk_data as src

    src.io.save(src.file(6865, "verify"), *report())
