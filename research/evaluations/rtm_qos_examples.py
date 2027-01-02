"""Past-only service selection and delayed retrieval of current measurements."""

import numpy as np

SEED = 506101001
WINDOW = 12
MIN_VALID = 9
NEAR = np.repeat([False, True], 4)


def split(repeat):
    """The two repetitions use disjoint sites and disjoint service pools."""
    if repeat not in (0, 1):
        raise ValueError("repeat must be 0 or 1")
    rng = np.random.default_rng(SEED)
    sites = rng.permutation(142).reshape(2, 71)[repeat]
    services = rng.permutation(4500).reshape(2, 2250)[repeat]
    return sites[:47], sites[47:], services


def _select(past, rng):
    """Return local column positions. Current observations are not an argument."""
    valid = np.isfinite(past) & (past > 0)
    eligible = np.flatnonzero(valid.sum(axis=0) >= MIN_VALID)
    n = len(eligible)
    if n < 12:
        return None
    choices = np.empty((8, 12), dtype=np.intp)
    for row in choices[:4]:
        row[:] = rng.choice(eligible, 12, replace=False)

    values = np.where(valid[:, eligible], past[:, eligible], np.nan)
    medians = np.nanmedian(values, axis=0)
    ordered = eligible[np.argsort(medians, kind="stable")]
    for row in choices[4:]:
        # Uniform among all pairs of nonintersecting edges on the sorted path.
        # (i,j) with i<j from 0..n-3 maps bijectively to edge starts i,j+1.
        i, j = np.sort(rng.choice(n - 2, 2, replace=False))
        pairs = np.array([[i, i + 1], [j + 1, j + 2]])
        if rng.integers(2):
            pairs = pairs[::-1]
        flips = rng.integers(2, size=2).astype(bool)
        pairs[flips] = pairs[flips, ::-1]
        row[:4] = ordered[pairs.ravel()]
        rest = np.ones(n, dtype=bool)
        rest[pairs] = False
        row[4:] = rng.choice(ordered[rest], 8, replace=False)
    return choices


def _cell(array, user, services, site, t, repeat, train):
    # The site ordinal (not a source identifier) seeds a fresh stream, so
    # dropping a cell cannot alter sampling in any other time or location.
    rng = np.random.default_rng([SEED, repeat, int(train), site, t])
    past = array[user, t - WINDOW : t][:, services]
    indices = _select(past, rng)
    if indices is None:
        return None
    past = np.asarray(past[:, indices].transpose(1, 0, 2), dtype=np.float64)
    past[~np.isfinite(past) | (past <= 0)] = np.nan

    # Current values can be missing or tied. Never resample in response.
    now = np.asarray(array[user, t, services[indices]], dtype=np.float64)
    now[~np.isfinite(now) | (now <= 0)] = np.nan
    return np.log(past), now[:, :4], np.log(now[:, 4:])


def samples(array, repeat, train):
    """h axes: example, oldest-to-newest time, then targets 0..3 and helpers 4..11.

    targets are raw seconds. h and candidates are natural logs. candidates
    contains the held-back current helper values for the observation broker.
    A selector receives h alone. Excluded cells = scheduled cells - len(h)//8.
    """
    if array.shape != (142, 64, 4500):
        raise ValueError("expected site, time, service axes")
    if not isinstance(train, (bool, np.bool_)):
        raise TypeError("train must be boolean")
    training, evaluation, services = split(repeat)
    users = training if train else evaluation
    times = range(12, 32) if train else range(32 + 16 * repeat, 48 + 16 * repeat)
    capacity = len(users) * len(times) * 8
    data = {
        "h": np.empty((capacity, WINDOW, 12), dtype=np.float64),
        "targets": np.empty((capacity, 4), dtype=np.float64),
        "candidates": np.empty((capacity, 8), dtype=np.float64),
        "site": np.empty(capacity, dtype=np.int64),
        "time": np.empty(capacity, dtype=np.int64),
        "near": np.empty(capacity, dtype=bool),
    }
    used = 0
    for site, user in enumerate(users):
        for t in times:
            cell = _cell(array, user, services, site, t, repeat, train)
            if cell is None:
                continue
            span = slice(used, used + 8)
            data["h"][span], data["targets"][span], data["candidates"][span] = cell
            data["site"][span] = site
            data["time"][span] = t
            data["near"][span] = NEAR
            used += 8
    return {k: v[:used] for k, v in data.items()}
