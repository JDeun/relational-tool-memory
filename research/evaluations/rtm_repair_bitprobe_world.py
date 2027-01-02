"""R6715. Paired potential direction and magnitude checks on one chosen source."""

import numpy as np

SEED = 671501
NAMES = ("stable", "swap", "replace", "mixture", "mirror")
PATHS = 32
LENGTH = 720


def simulate(dist, v):
    """The evaluator releases just the purchased question's bit at each offer."""
    mass = np.asarray(dist["mass"], dtype=float)
    parts, reverse = np.asarray(v["part"]), np.asarray(v["reverse"])
    if (
        parts.ndim != 2
        or parts.shape[1] != 2
        or mass.shape != (2, len(parts))
        or reverse.shape != (len(parts),)
        or reverse.dtype.kind not in "iu"
        or not np.isfinite(parts).all()
        or not np.isfinite(mass).all()
        or (mass < 0).any()
        or (mass.sum(1) <= 0).any()
        or (reverse < 0).any()
        or (reverse >= len(parts)).any()
    ):
        raise ValueError("Invalid source table")
    channel = parts.sum(-1)
    sign = np.sign(channel)
    high = np.abs(channel) >= 0.6
    if (
        (mass[:, sign == 0] > 0).any()
        or not np.array_equal(reverse[reverse], np.arange(len(reverse)))
        or not np.array_equal(sign[reverse], -sign)
        or not np.array_equal(high[reverse], high)
        or not np.allclose(mass[:, reverse], mass, rtol=0, atol=1e-14)
    ):
        raise ValueError("Expected mirrored records with unchanged magnitude class")

    # Preserve the R6709 draw order with an independent seed.
    rng = np.random.default_rng(SEED)

    def draw():
        return np.stack(
            [rng.choice(len(p), (PATHS, LENGTH, 2), p=p / p.sum()) for p in mass]
        ).astype(np.int32)

    observed = draw()
    fresh = draw()
    shape = observed.shape[:-1]
    ticket = np.argsort(rng.random((2, PATHS, 15, 48)), axis=-1).reshape(shape)
    onset = rng.integers(150, 231, size=shape[:2])
    end = rng.integers(450, 531, size=shape[:2])
    when = rng.integers(2, size=(*shape[:2], LENGTH // 2))
    first = rng.integers(2, size=shape[:2])
    noise = rng.random(shape) < 0.03
    mix = rng.random(shape) < 0.70

    t = np.arange(LENGTH)
    offer = (when[..., None] == np.arange(2)).reshape(shape)
    selected = np.where(offer, first[..., None] ^ ((t // 2) % 2), -1).astype(np.int8)
    active = (t >= onset[..., None]) & (t < end[..., None])
    swapped = observed[..., ::-1]
    opposite = sign[observed[..., 0]] != sign[observed[..., 1]]
    mirror = np.where(opposite[..., None], reverse[observed], observed)
    mixture = np.where(mix[..., None], swapped, fresh)
    changed = np.stack([observed, swapped, fresh, mixture, mirror])
    clean = np.where(active[..., None], changed, observed).astype(np.int32)
    damage = sign[clean] != sign[observed]
    strength = high[clean] != high[observed]

    # Gather one source before exposing the two counterfactual question types.
    def answer(mismatch):
        paid = np.where(selected == 0, mismatch[..., 0], mismatch[..., 1])
        return offer & (paid ^ noise)

    bits = np.stack((answer(damage), answer(strength)), axis=-1)
    np.testing.assert_array_equal(damage[1], damage[4])
    np.testing.assert_array_equal(bits[1, ..., 0], bits[4, ..., 0])
    np.testing.assert_array_equal(bits[4, ..., 1], offer & noise)
    return {
        "observed": observed,
        "fresh": fresh,
        "ticket": ticket.astype(np.int8),
        "onset": onset,
        "end": end,
        "selected": selected,
        "clean": clean,
        "damage": damage,
        "bits": bits,
        "noise": noise,
        "mix": mix,
    }
