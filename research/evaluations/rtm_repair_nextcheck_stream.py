"""R6703. Shared observations with randomized change times and paired audits."""

import numpy as np

SEED = 670301
NAMES = ("stable", "recovery", "exchange", "RFR")
PATHS = 32
LENGTH = 720


def simulate(dist, v):
    """The latent schedules and potential replies are for the evaluator only."""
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
    sign = np.sign(parts.sum(-1))
    if (
        (mass[:, sign == 0] > 0).any()
        or not np.array_equal(reverse[reverse], np.arange(len(reverse)))
        or not np.array_equal(sign[reverse], -sign)
        or not np.allclose(mass[:, reverse], mass, rtol=0, atol=1e-14)
    ):
        raise ValueError("Expected symmetric directions for each reachable record")

    rng = np.random.default_rng(SEED)

    def draw():
        return np.stack(
            [rng.choice(len(p), (PATHS, LENGTH, 2), p=p / p.sum()) for p in mass]
        ).astype(np.int32)

    observed = draw()
    fresh = draw()
    uniform = rng.random(observed.shape)
    shape = observed.shape[:-1]
    ticket = np.argsort(rng.random((2, PATHS, 15, 48)), axis=-1).reshape(shape)
    when = rng.integers(2, size=(2, PATHS, LENGTH // 2, 1))
    offer = (when == np.arange(2)).reshape(shape)
    coin = rng.integers(2, size=shape).astype(np.int8)
    random = np.where(offer, coin, -1).astype(np.int8)

    onset = rng.integers(150, 231, size=shape[:2])
    end = rng.integers(450, 531, size=shape[:2])
    # Fourteen full durations cover 720 requests even at the minimum length.
    durations = rng.integers(55, 126, size=(*shape[:2], 14))
    t = np.arange(LENGTH)
    middle = (t >= onset[..., None]) & (t < end[..., None])
    segment = (t >= durations.cumsum(-1)[..., None]).sum(-2)
    side = (np.arange(PATHS) % 2)[None, :, None]
    focal = side[..., None] == np.arange(2)
    rates = np.empty((4, *observed.shape))
    rates[0] = np.where(focal, 0.035, 0.065)
    rates[1] = np.where(focal, np.where(middle[..., None], 0.83, 0.04), 0.07)
    rates[2] = np.where(focal ^ (segment[..., None] % 2 == 1), 0.81, 0.05)
    rates[3] = np.where(focal, 0.84, 0.09)
    event = uniform < rates
    clean = np.where(event, reverse[observed], observed).astype(np.int32)
    # In the outer RFR phases a replacement may still agree with the original.
    clean[3] = np.where(event[3] & ~middle[..., None], fresh, clean[3])
    return {
        "observed": observed,
        "ticket": ticket.astype(np.int8),
        "offer": offer,
        "coin": coin,
        "random": random,
        "clean": clean,
        "damage": sign[clean] != sign[observed],
        "onset": onset,
        "end": end,
        "durations": durations,
        "replace": ~middle,
        "rates": rates,
    }


def report():
    import rtm_repair_nextcheck_bank as src

    selection = src.io.load(src.file(6702, "select"), src.PINS[6702])
    if not np.array_equal(selection["chosen"], [2, 7]):
        raise ValueError("Unexpected development winner")
    data = simulate(src.load(6441, "source-mass"), src.load(6412, "reweight-channel"))
    return {
        "run": 6703,
        "registration": src.REG,
        "selection": src.PINS[6702],
        "seed": SEED,
        "scenarios": NAMES,
        "sources": [src.PINS[k] for k in (6412, 6441, 6702)],
        "layout": "Randomized transitions by group and path. Observed IDs, tickets, opportunities and random comparator coins shared across four mechanisms. Only purchased mismatch bits cross into acquisition; clean outcomes remain scoring keys.",
    }, data


if __name__ == "__main__":
    import rtm_repair_nextcheck_bank as s

    s.io.save(s.file(6703, "stream"), *report())
