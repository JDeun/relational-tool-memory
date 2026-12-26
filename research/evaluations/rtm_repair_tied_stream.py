"""R6566. Draw paired online histories with private, changing source corruption."""

import numpy as np
import rtm_repair_source_mass as mass
import rtm_repair_tied_data as data

io = data.io
PINS = data.PINS
DEST = data.file(6566, "stream")
SCENARIOS = ("stable", "moderate", "strong", "fast", "irregular")
PATHS = 16
LENGTH = 720
SEED = 656601


def simulate(dist, reverse, *, seed=SEED):
    rng = np.random.default_rng(seed)
    shape = (2, PATHS, LENGTH)
    order = np.argsort(rng.random((*shape[:2], 15, 48)), axis=-1).reshape(shape)
    ids = np.stack(
        [rng.choice(len(p), (*shape[1:], 2), p=p / p.sum()) for p in dist["mass"]]
    )
    offered = (
        rng.integers(2, size=(*shape[:2], LENGTH // 2, 1)) == np.arange(2)
    ).reshape(shape)
    explore = rng.random(shape) < 0.25
    coin = rng.integers(2, size=shape, dtype=np.int8)
    noise = rng.random(ids.shape)
    rates = []
    for peak, period in zip((0.04, 0.36, 0.82, 0.82), (240, 240, 240, 48), strict=True):
        active = (np.arange(PATHS)[:, None] + np.arange(LENGTH) // period) % 2
        rates.append(np.where(active[..., None] == np.arange(2), peak, 0.04))
    varying = np.array(
        [[0.10, 0.28], [0.73, 0.07], [0.09, 0.09], [0.16, 0.68], [0.06, 0.34]]
    )
    stage = np.searchsorted([131, 310, 397, 621], np.arange(LENGTH), side="right")
    schedule = np.repeat(varying[stage][None], PATHS, axis=0)
    schedule[1::2] = schedule[1::2, :, ::-1].copy()
    rates.append(schedule)
    rates = np.stack(rates)
    damage = noise[None] < rates[:, None]
    observed = np.where(damage, reverse[ids], ids)
    if not np.all(offered.reshape(2, PATHS, -1, 2).sum(-1) == 1):
        raise ValueError("Unbalanced checks")
    return {
        "ticket": order.astype(np.int8),
        "offered": offered,
        "explore": explore,
        "coin": coin,
        "observed": observed.astype(np.int16),
        "clean": ids.astype(np.int16),
        "damage": damage,
        "rates": rates,
    }


def report():
    dist = io.load(mass.DEST, PINS[6441])
    v = io.load(mass.previous.score.channel.DEST, PINS[6412])
    np.testing.assert_array_equal(v["part"][v["reverse"]], -v["part"])
    return {
        "run": 6566,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6441, 6563)],
        "seed": SEED,
        "scenarios": SCENARIOS,
        "layout": "Group, independent path, time. Observed indices and hidden damage prepend scenario and append source. Ground truth, damage and rates are for simulator and grading only. Coupled scenarios share the same draw, requests and random coins.",
    }, simulate(dist, v["reverse"])


if __name__ == "__main__":
    io.save(DEST, *report())
