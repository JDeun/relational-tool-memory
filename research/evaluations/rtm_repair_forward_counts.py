"""R7374. Independent expectation across paired worlds and receipt errors."""

import numpy as np

_EPS = 1e-12
_SHAPE = (2, 4, 2, 128, 252)


def verify_extra(mass, raw):
    """Remove the unit background weight, retaining only probe-matched rules."""
    mass, raw = np.asarray(mass), np.asarray(raw)
    if (
        mass.shape != (7, 128, 4, 2)
        or raw.shape != _SHAPE
        or not np.isfinite(mass).all()
        or not (mass >= 0).all()
    ):
        raise ValueError("Invalid rule masses or vote layout")
    for observed, channel in enumerate((3, 6)):
        # The remaining factor of three cancels in the comparison. No
        # receipt bucket gets special weight in this control.
        matching = mass[channel].astype(float) - mass[0]
        if (matching < 0).any():
            raise ValueError("An active branch lost its unit background")
        first, second = matching.sum(1).T
        expected = np.sign(first - second)
        if not (raw[:, :, observed, :, 251] == expected).all():
            raise ValueError("Incorrect probe-only vote")


def _decisions(groups, passed):
    by_tool = groups.mean(1)
    gaps = []
    for omitted in (-1, *range(8)):
        # Select the strongest direct rule anew on each retained set.
        mean = by_tool[:, np.arange(8) != omitted].mean(1)
        refs = np.column_stack((mean[:, [3, 4, 0, 1, 2]], mean[:, 6:].max(1)))
        gaps.append(mean[:, 5:6] - refs)
    gaps = np.stack(gaps, axis=1)
    bars = np.array([0.01, 0.01, 0.03, 0.01, 0.01, 0.01])
    valid = (gaps[:, 0] >= bars - _EPS) & (gaps[:, 1:] > _EPS).all(1) & passed[:, None]
    return {"gaps": gaps, "trust": valid[:, :2], "internal": valid[:, 2:]}


def counts(index, truth, raw, passed):
    """Keep one credit per request, integrating both possible worlds equally."""
    index, truth, raw, passed = map(np.asarray, (index, truth, raw, passed))
    if (
        index.ndim != 2
        or index.shape[0] != 128
        or index.shape[1] < 1
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 16))
        or truth.shape != (2, 128)
        or not np.isin(truth, (-1, 1)).all()
        or raw.shape != _SHAPE
        or not np.isin(raw, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid paired-world requests, votes, or physical checks")

    branches = np.empty((2, 2, 4, 2, 8, 252))
    for world in (0, 1):
        correct = truth[world, :, None]
        credit = np.where(raw == 0, 0.5, raw == correct)
        for tool in range(8):
            branches[world, :, :, :, tool] = credit[..., index[:, 0] == tool, :].mean(3)

    def expected(p, error):
        total = np.zeros((2, 8, 252))
        for world, damage, bit in np.ndindex(2, 4, 2):
            probability = (p if damage == 0 else (1 - p) / 3) * (
                error if bit else 1 - error
            )
            total += 0.5 * probability * branches[world, :, damage ^ world, bit ^ world]
        return total

    quality = (0.25, 0.5, 0.7, 0.95)
    groups = np.stack(
        [expected(p, e) for p in quality for e in (0.05, 0.20, 0.35)], axis=1
    )
    clean = np.stack([expected(p, 0) for p in quality], axis=1)
    return {"groups": groups, "clean": clean, **_decisions(groups, passed)}
