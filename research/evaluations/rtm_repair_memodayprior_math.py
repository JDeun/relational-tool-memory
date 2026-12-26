"""Independent R8674 selection audit and R8671 accuracy by need for the notice."""

import numpy as np


def _binary(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in "iub" or not ((x == 0) | (x == 1)).all():
        raise ValueError(f"Expected binary states of shape {shape}")
    return x


def verify_masks(public):
    """Rank each group in arrival order without observing the survey response."""
    shape = (2, 512, 8)
    repairs = _binary(public["repairs"], (*shape, 16))
    if repairs.dtype != np.int64:
        raise ValueError("Expected int64 repair records")
    prior = _binary(public["prior"], (*shape, 2))
    current = _binary(public["current"], (*shape, 2))
    changed = prior != current
    equal = changed[..., 0] == changed[..., 1]
    counts = repairs.sum(axis=-1)
    draw = np.random.default_rng(867403).random(shape)
    out = np.zeros((5, *shape), dtype=bool)
    for env, batch in np.ndindex(shape[:2]):
        same = equal[env, batch]
        k = counts[env, batch]
        eligible = [j for j in range(8) if k[j] >= 3]
        priority = sorted(eligible, key=lambda j: (not same[j], -k[j]))
        risk = sorted(eligible, key=lambda j: -k[j])
        random = sorted(range(8), key=draw[env, batch].__getitem__)
        random_equal = [j for j in random if same[j]]
        for arm, order in enumerate((priority, risk, [], random, random_equal)):
            out[arm, env, batch, order[:2]] = True
    return out


def blind(pred, target, flags, prior):
    """Pool seeds, splitting by whether the two subjects imply the same date."""
    shape = (256, 32, 4)
    pred, target = np.asarray(pred), np.asarray(target)
    for days, expected in ((pred, (2, 3, 14, *shape)), (target, shape)):
        if (
            days.shape != expected
            or days.dtype.kind not in "iu"
            or ((days < 0) | (days > 7)).any()
        ):
            raise ValueError("Expected integer delivery day codes in [0, 7]")
    flags = _binary(flags, (32, 4, 2))
    prior = _binary(prior, (256, 32, 2))
    changes = np.count_nonzero(flags != prior[:, :, None, :], axis=-1)
    equal = changes != 1
    if not (equal.sum(axis=-1) == 2).all():
        raise ValueError("Expected equal signs in two states per notice and account")
    hits = (pred == target).sum(axis=1)
    return np.stack(
        [
            hits[..., group].sum(axis=-1) / (3 * group.sum())
            for group in (equal, ~equal)
        ],
        axis=1,
    )
