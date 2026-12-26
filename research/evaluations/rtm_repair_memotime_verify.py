"""R7547. Replay both chronologies of each conflicting pair without routing labels."""

import numpy as np

_SHAPE = (2, 7, 32, 8, 2, 2, 5)


def _sign(x):
    return np.where(abs(x) <= 1e-12, 0, np.sign(x)).astype(np.int8)


def choices(margin):
    """Keep both input-output pairs intact when swapping their temporal order."""
    x = np.asarray(margin, dtype=np.float64)
    if x.shape != (2, 32, 2, 2, 2, 2, 2, 7, 9) or not np.isfinite(x).all():
        raise ValueError("Malformed frozen margins")
    result = np.empty(_SHAPE, dtype=np.int8)
    for group, (lang, alias, slip) in enumerate(np.ndindex(2, 2, 2)):
        # Read only a function request. The slip is part of the unedited prompt.
        row = x[:, :, lang, alias, alias, slip, :, :, :7]
        for a in (0, 1):
            joint = _sign(row[:, :, a, 4])
            if not np.array_equal(joint, _sign(row[:, :, 1 - a, 1])):
                raise ValueError("Identical records depend on the latent world")
            first, second = row[:, :, a, 6], row[:, :, 1 - a, 2]
            for latest, (new, old) in enumerate(((first, second), (second, first))):
                recent, earlier = _sign(new), _sign(old)
                switch = np.where(recent != earlier, recent, joint)
                decisions = np.stack(
                    (joint, recent, earlier, switch, _sign(new - old)), axis=-1
                )
                result[:, :, :, group, a, latest] = decisions.transpose(0, 2, 1, 3)
    return result


def _adjusted(gain):
    """Exact two-sided paired test with both items in each style flipped together."""
    if gain.shape != (2, 32):
        raise ValueError("Expected one difference per model and item")
    draws = np.zeros((2, 1), dtype=np.int64)
    for effect in (gain[:, :16] + gain[:, 16:]).T:
        draws = np.concatenate(
            (draws - effect[:, None], draws + effect[:, None]), axis=1
        )
    hits = np.count_nonzero(abs(draws) >= abs(gain.sum(1, keepdims=True)), axis=1)
    # The lower p-value pays the factor of two. Both adjusted values must
    # be at least that large, including when the unadjusted values tie.
    return np.minimum(1.0, np.maximum(hits, 2 * hits.min()) / 65536)


def recount(votes):
    if (
        votes.shape != _SHAPE
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid timing decisions")
    # Score in half-points conditional on the most recent record being correct.
    # When it is wrong, each decision earns exactly the complementary credit.
    points = np.zeros((2, 7, 32, 8, 5), dtype=np.int64)
    for a, latest in np.ndindex(2, 2):
        truth = 1 - 2 * (a ^ latest)
        points += 1 + truth * votes[..., a, latest, :]
    total = points.sum((2, 3))
    maximum = 32 * 8 * 4 * 2
    accuracy = np.stack(
        [
            (r * total + (10 - r) * (maximum - total)) / (10 * maximum)
            for r in (8, 5, 2)
        ],
        axis=2,
    )
    if (
        not (accuracy[..., 0] == 0.5).all()
        or (accuracy < 0.2).any()
        or (accuracy > 0.8).any()
    ):
        raise ValueError("Chronology violates the conditional information bound")
    # At r=.8 the gain is 0.6 times this recent-correct contrast, with
    # its signs and paired permutation counts unchanged.
    gain = points[:, 0, ..., 4] - points[:, 0, ..., 1]
    adjusted = _adjusted(gain.sum(2))
    language = gain.reshape(2, 32, 2, 4).sum((1, 3))
    passed = (
        (adjusted <= 0.05) & (60 * gain.sum((1, 2)) >= maximum) & (language > 0).all(1)
    )
    return {"accuracy": accuracy, "adjusted": adjusted, "passed": passed}


def verify(margin, z, y):
    rebuilt = choices(margin)
    np.testing.assert_array_equal(rebuilt, z["choices"])
    result = recount(rebuilt)
    for name, expected in result.items():
        saved = np.asarray(y[name])
        if saved.shape != expected.shape or not np.isfinite(saved).all():
            raise ValueError(f"Malformed {name}")
        if expected.dtype.kind == "b":
            np.testing.assert_array_equal(saved, expected, strict=True)
        else:
            np.testing.assert_allclose(saved, expected, atol=1e-12, rtol=0)
    return result


def report():
    import rtm_repair_memotime_policy as p

    margin = p.io.load(p.src.file(7539, "policy"), p.PINS[7539])["margin"]
    z = p.io.load(p.DEST, p.PINS[7545])
    y = p.io.load(p.file(7546, "score"), p.PINS[7546])
    return {
        "run": 7547,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7539, 7545, 7546)],
        "layout": "Rebuild both chronologies and five decisions. Complement recent-correct scores and verify language gates and two Holm-adjusted style tests.",
    }, verify(margin, z, y)


if __name__ == "__main__":
    import rtm_repair_memotime_policy as policy

    policy.io.save(policy.file(7547, "verify"), *report())
