"""R6906. Validate expected performance via correlations and binary contrasts."""

from math import comb

import numpy as np
import rtm_repair_dispatch_data as d
import rtm_repair_dispatchgate_policy as g

io, PINS = g.io, g.PINS
DEST = g.file(6906, "verify")
SIGNS = d.SIGNS.astype(float)


def moments(flip):
    if (
        flip.shape != (17, 21)
        or not np.isfinite(flip).all()
        or flip.min() < 0
        or flip.max() > 1
        or flip[:, 10].any()
    ):
        raise ValueError("Invalid gate")
    # Simultaneously reversing both historical relation signs leaves the
    # decision probability fixed. Thus both cross-slot correlations vanish.
    np.testing.assert_allclose(flip, flip[::-1, ::-1], rtol=0, atol=1e-14)

    def weights(n, sign):
        a, b = 20 + 3 * sign, 20 - 3 * sign
        return np.array(
            [comb(n, i) * a**i * b ** (n - i) / 40**n for i in range(n + 1)]
        )

    prior = weights(16, 1) @ flip
    # The weak state equals the same mixture on agreement and disagreement:
    # (1-w)*observed_weak + w*sign(new majority)*observed_strong.
    mix = []
    for c in (1, 0, -1):
        w = prior * weights(20, c)
        mu = w.sum()
        nu = c * (w[11:].sum() - w[:10].sum())
        direct = (1 - mu) * 0.25
        via = 0.6 * nu
        mix.append([direct + via, 0.25, via - direct, direct + via])
    return np.array(mix)


def by_moment(choice, side, weak, size=48):
    # Targets are balanced. Inverting both responses leaves the product
    # fixed and reverses the target. Only the linear coefficients contribute.
    if (
        choice.ndim != 5
        or choice.shape[2:] != (2, size, 4)
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError("Need two strong assignments and four state signs")
    if side.shape != (size,) or not np.isin(side, [0, 1]).all() or weak.shape != (3, 4):
        raise ValueError("Incomplete requested sides or weak moments")
    coef = choice @ SIGNS / 4
    per_ticket = np.take_along_axis(coef, side[None, None, None, :, None], -1)[..., 0]
    corr = np.where(side == np.arange(2)[:, None, None, None], 0.60, weak[..., None])
    return 0.5 + np.einsum("mrst,scht->mrcht", per_ticket, corr) / 4


def check(raw, policy, gated, side, flip, old, new):
    weak = moments(flip)
    prior = np.repeat(policy["choice"][:, :, None], 2, axis=2)
    prior[:, 6] = SIGNS.T[:, None, :]
    prior[:, 8] = SIGNS[:, side].T
    errors = []
    for decisions, actual in ((prior, old), (gated, new)):
        derived = by_moment(decisions, side, weak)
        if derived.shape != actual.shape or not np.isfinite(actual).all():
            raise ValueError("Invalid rates")
        errors.append(abs(derived - actual).max())
    logits = policy["score"][:, [0, 1, 3]]
    err = abs(logits - (logits @ SIGNS / 4) @ SIGNS.T)
    if not np.isfinite(err).all() or max(*errors, err.max()) > 1e-12:
        raise ValueError("Binary projection or moment mismatch")
    # Descriptive diagnostics only. Retain the raw single-display choice
    # rather than attributing the contrasts to a single generation.
    raw_a = []
    replay = []
    for r in raw:
        raw_a.append(
            [
                np.count_nonzero(r[k][..., 0] > r[k][..., 1])
                for k in ("signed", "literal")
            ]
        )
        z = r["correctionLogits"].astype(float)
        margin = z[..., 0] - z[..., 1]
        replay.append(
            [
                np.count_nonzero(margin[0] != margin[1]),
                np.count_nonzero(z[0].argmax(-1) != z[1].argmax(-1)),
                np.max(abs(z[2] - z[0])),
            ]
        )
    return {
        "errors": np.array(errors),
        "projection": err.max((2, 3)),
        "weak": weak,
        "rawA": np.array(raw_a),
        "physical": np.array(replay),
        "checked": np.asarray(old.size + new.size),
        "passed": np.asarray(True),
    }


def report():
    raw = [io.load(d.file(i, m), PINS[i]) for i, m in enumerate(d.MODELS, 6899)]
    p = io.load(d.file(6901, "policy"), PINS[6901])
    before = io.load(d.file(6902, "score"), PINS[6902])
    gate = io.load(g.DEST, PINS[6904])
    after = io.load(g.file(6905, "score"), PINS[6905])
    flip = io.load(d.DEST, PINS[6898])["flip"]
    return {
        "run": 6906,
        "registration": g.REG,
        "sources": [PINS[i] for i in (6898, 6899, 6900, 6901, 6902, 6904, 6905)],
        "layout": "Expected rates from the two signed moments for each assignment. Projection errors for the internal, tangent and literal contrast scores. Post hoc raw A counts out of 384 per backbone for internal and literal. Physical replay columns are changed margins, changed raw argmaxes out of four, and maximum restored logit error.",
    }, check(
        raw, p, gate["choice"], before["side"], flip, before["rate"], after["rate"]
    )


if __name__ == "__main__":
    io.save(DEST, *report())
