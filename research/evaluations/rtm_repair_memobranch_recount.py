"""R7508. Independent paired scores for the four-direction memory experiment."""

import numpy as np


def _adjusted(points):
    """Flip one sign per style, keeping its two operation pairs together."""
    totals = points[:, :16] + points[:, 16:]
    differences = totals[..., :1] - totals[..., 1:9]
    draws = np.zeros((1, 2, 8), dtype=np.int16)
    for effect in differences.transpose(1, 0, 2):
        draws = np.concatenate((draws + effect, draws - effect), axis=0)
    observed = abs(differences.sum(1))
    count = np.count_nonzero(abs(draws) >= observed, axis=0)
    # All contrasts share the same denominator. At a tied count, use its
    # first Holm rank and propagate the largest adjustment seen so far.
    corrected = np.empty_like(count)
    upper = 0
    for value in np.unique(count):
        upper = max(upper, value * np.count_nonzero(count >= value))
        corrected[count == value] = min(upper, len(draws))
    return corrected / len(draws)


def _sources(gates):
    if gates.dtype.kind != "b" or gates.shape != (2, 32, 2, 2, 2, 4):
        raise ValueError("Expected four binary decisions for each source assignment")
    # For request zero, the first mapping requires memory and the second
    # blocks it. Request one requires exactly the opposite two decisions.
    good_zero = gates[:, :, :, 0, 0] & ~gates[:, :, :, 1, 0]
    good_one = ~gates[:, :, :, 0, 1] & gates[:, :, :, 1, 1]
    lang = good_zero.sum(1) + good_one.sum(1)
    counts = lang.sum(1)
    valid = (
        (100 * counts[:, 0] >= 65 * 128)
        & (100 * (counts[:, 0] - counts[:, 1]) >= 5 * 128)
        & (100 * lang[..., 0] >= 60 * 64).all(1)
    )
    return {"both": counts / 128, "bothLanguage": lang / 64, "sourceValid": valid}


def recount(z):
    """Use routed votes for utility and ungated paths for function-only diagnostics."""
    votes, paths = (np.asarray(z[k]) for k in ("votes", "paths"))
    for x in (votes, paths):
        if (
            x.shape != (2, 32, 2, 2, 2, 2, 2, 16)
            or x.dtype.kind != "i"
            or not np.isin(x, [-1, 0, 1]).all()
        ):
            raise ValueError("Invalid signed response table")
    points = np.zeros((2, 32, 2, 16), dtype=np.int16)
    function = np.zeros((2, 16), dtype=np.int64)
    different = np.zeros(2, dtype=np.int64)
    for lang, mapping, request, slip, world in np.ndindex(2, 2, 2, 2, 2):
        key = (slice(None), slice(None), lang, mapping, request, slip, world)
        target = world if mapping == request else slip
        points[:, :, lang] += 1 + (1 - 2 * target) * votes[key]
        if mapping == request:
            choice = paths[key]
            function += (1 + (1 - 2 * world) * choice).sum(1)
            different += np.count_nonzero(choice[..., 0] != choice[..., 2], axis=1)

    # One pair has 32 decisions. Each awards 0, 1 or 2 half-points.
    adjusted = _adjusted(points.sum(2, dtype=np.int16))
    lang = points.sum(1)
    count = lang.sum(1)
    lead = lang[..., :1] - lang[..., 1:9]
    unique = (
        (adjusted <= 0.05) & (100 * lead.sum(1) >= 2 * 2048) & (lead > 0).all(1)
    ).all(1)
    return {
        "accuracy": count / 2048,
        "language": lang / 1024,
        "function": function / 1024,
        "adjusted": adjusted,
        "unique": unique,
        "different": different,
        **_sources(np.asarray(z["gates"])),
    }
