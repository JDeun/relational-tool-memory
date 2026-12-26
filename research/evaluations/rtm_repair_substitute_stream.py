"""R6579. Observationally paired worlds with different rewrite mechanisms."""

import numpy as np
import rtm_repair_drift_stream as old

io = old.io
PINS = old.PINS
mass = old.mass
REG = "ac0bb55d25bc4beac0eb302c4afbdf883f104f69"
SEED = 657901
SCENARIOS = ("FFF", "RRR", "FRF", "RFR")
PATHS = 48
LENGTH = 720


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-substitute-{label}.json"


DEST = file(6579, "stream")


def simulate(d, v, *, seed=SEED, paths=PATHS):
    h = d["mass"]
    rev = v["reverse"]
    np.testing.assert_allclose(h, h[:, rev], rtol=0, atol=1e-14)
    np.testing.assert_allclose(d["delta"], -d["delta"][:, rev], atol=1e-14, rtol=0)
    x = v["part"].sum(-1)
    if (h[:, x == 0] > 0).any():
        raise ValueError("Ambiguous sign")
    np.testing.assert_allclose(h @ np.sign(x), 0, atol=1e-14, rtol=0)
    rng = np.random.default_rng(seed)

    def draw():
        return np.stack(
            [rng.choice(len(p), (paths, LENGTH, 2), p=p / p.sum()) for p in h]
        )

    seen = draw()
    fresh = draw()
    ticket = np.argsort(rng.random((2, paths, 15, 48)), axis=-1).reshape(
        2, paths, LENGTH
    )
    rates = np.where((np.arange(paths) % 2)[:, None] == np.arange(2), 0.82, 0.04)
    event = rng.random(seen.shape) < rates[:, None, :]
    mode = np.repeat(np.array([[k == "R" for k in s] for s in SCENARIOS]), 240, axis=1)
    rewrite = np.where(mode[:, None, None, :, None], fresh, rev[seen])
    clean = np.where(event, rewrite, seen)
    offered = (rng.integers(2, size=(2, paths, 360, 1)) == np.arange(2)).reshape(
        ticket.shape
    )
    selected = np.where(offered, rng.integers(2, size=ticket.shape), -1)
    return {
        "ticket": ticket.astype(np.int8),
        "observed": seen.astype(np.int16),
        "clean": clean.astype(np.int16),
        "event": event,
        "rates": rates,
        "replacement": mode,
        "selected": selected.astype(np.int8),
    }


def report():
    d = io.load(mass.DEST, PINS[6441])
    v = io.load(mass.previous.score.channel.DEST, PINS[6412])
    return {
        "run": 6579,
        "registration": REG,
        "seed": SEED,
        "scenarios": SCENARIOS,
        "sources": [PINS[i] for i in (6412, 6441, 6532)],
        "layout": "Observed IDs and rewrite events indexed by population, path, time, source. Clean IDs additionally indexed by scenario. F reverses the observed history. R independently redraws the clean history. Observed history, event and inspection schedule shared across worlds.",
    }, simulate(d, v)


if __name__ == "__main__":
    io.save(DEST, *report())
