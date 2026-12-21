"""R6909. Check every order by signed moments and enumerate all scalar cuts."""

import numpy as np
import rtm_repair_dispatch_data as d
import rtm_repair_dispatchgate_verify as audit
import rtm_repair_singlebias_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6909, "verify")


def enumerate_cuts(raw, lang, side, weak):
    """Use the trusted-mode target correlation averaged over both strong roles."""
    if (
        raw.shape != (2, 2, 48, 4)
        or not np.isfinite(raw).all()
        or lang.shape != (48,)
        or not np.isin(lang, [0, 1]).all()
        or (lang == 0).sum() != 24
    ):
        raise ValueError("Expected 24 requests per language and two displays")
    strength = (0.6 + weak[:, 0].mean()) / 2
    target = d.SIGNS[:, side].T
    best = np.empty((2, 2))
    counts = np.empty((2, 2), dtype=int)
    for m, k in np.ndindex(2, 2):
        mask = lang == k
        margins = raw[m][:, mask, :]
        # Each cut acts on every score at once, including all its ties.
        # The first cut selects A everywhere, the last one selects B.
        cuts = np.r_[-np.inf, np.unique(margins)]
        actions = np.where(margins > cuts[:, None, None, None], 1, -1)
        coef = (actions * target[mask]).mean(axis=(1, 2, 3))
        best[m, k] = (1 + strength * coef.max()) / 2
        counts[m, k] = len(cuts)
    return best, counts


def verify(flip, policy, old, score):
    weak = audit.moments(flip)
    side = old["side"]
    choice, lang = policy["choice"], policy["lang"]
    np.testing.assert_array_equal(lang, old["lang"])
    if choice.shape != (2, 8, 2, 2, 48, 4):
        raise ValueError("Incomplete single-order choices")
    rates = np.stack(
        [audit.by_moment(choice[:, :, order], side, weak) for order in (0, 1)],
        axis=2,
    )
    best, counts = enumerate_cuts(policy["raw"], lang, side, weak)
    errors = []
    for actual, expected in ((rates, score["rate"]), (best, score["ceiling"])):
        if actual.shape != expected.shape or not np.isfinite(expected).all():
            raise ValueError("Incomplete rates or threshold bounds")
        errors.append(np.abs(actual - expected))
    rate_error, ceiling_error = errors
    worst = max(rate_error.max(), ceiling_error.max())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Order-specific expectation or threshold bound differs")
    return {
        "rateError": rate_error.max(axis=(3, 4, 5)),
        "ceilingError": ceiling_error,
        "maxError": np.asarray(worst),
        "cuts": counts,
        "checked": np.asarray(rates.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(d.DEST, PINS[6898])
    old = io.load(d.file(6902, "score"), PINS[6902])
    policy = io.load(src.DEST, PINS[6907])
    score = io.load(src.file(6908, "score"), PINS[6908])
    return {
        "run": 6909,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6898, 6902, 6907, 6908)],
        "layout": "Moment errors by backbone, reader and display. Independent exhaustive cut counts and ceiling errors by backbone and language. Checked counts rate entries only.",
    }, verify(data["flip"], policy, old, score)


if __name__ == "__main__":
    io.save(DEST, *report())
