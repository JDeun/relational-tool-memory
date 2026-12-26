"""R6590. Fresh counterbalanced paths for both corruption mechanisms."""

import numpy as np
import rtm_repair_replica_data as data
import rtm_repair_substitute_stream as sub
import rtm_repair_tied_stream as old

io = data.io
PINS = data.PINS
mass = old.mass
DEST = data.file(6590, "stream")
SCENARIOS = (*old.SCENARIOS, *sub.SCENARIOS[2:])
PATHS = old.PATHS
LENGTH = old.LENGTH
SEEDS = (659001, 659002)


def simulate(d, v):
    primary = old.simulate(d, v["reverse"], seed=SEEDS[0])
    held = sub.simulate(d, v, seed=SEEDS[1], paths=PATHS)

    def repeat(x, n):
        return np.broadcast_to(x, (n, *x.shape))

    def join(x, y):
        return np.concatenate([repeat(x, 5), repeat(y, 2)], axis=0)

    observed = np.concatenate([primary["observed"], repeat(held["observed"], 2)])
    clean = np.concatenate([repeat(primary["clean"], 5), held["clean"][2:]])
    signs = np.sign(v["part"].sum(-1))
    damage = signs[clean] != signs[observed]
    np.testing.assert_array_equal(damage[:5], primary["damage"])
    coin = held["selected"].clip(0)
    return {
        "observed": observed,
        "clean": clean,
        "damage": damage,
        "ticket": join(primary["ticket"], held["ticket"]),
        "coin": join(primary["coin"], coin),
        "offered": join(primary["offered"], held["selected"] >= 0),
        "explore": join(primary["explore"], np.ones_like(coin, bool)),
        "rates": primary["rates"],
        "event": held["event"],
        "replacement": held["replacement"][2:],
    }


def report():
    d = io.load(mass.DEST, PINS[6441])
    v = io.load(mass.previous.score.channel.DEST, PINS[6412])
    return {
        "run": 6590,
        "registration": data.REG,
        "scenarios": SCENARIOS,
        "seeds": SEEDS,
        "sources": [PINS[n] for n in (6412, 6441, 6587)],
        "layout": "Scenario, population, independent trajectory, time, optional source. The first five and last two scenarios are coupled within each panel. The latter share observations, events and query schedules. Damage denotes direction disagreement. Only acquired bits go to the learner.",
    }, simulate(d, v)


if __name__ == "__main__":
    io.save(DEST, *report())
