"""R6798. New paid trajectories for previously recorded scenario families."""

import numpy as np
import rtm_repair_centered_data as src
import rtm_repair_crossbody_data as earlier
import rtm_repair_tied_stream as sim

io, PINS, REG = src.io, src.PINS, src.REG
SEEDS = (679801, 679802)
DEST = src.file(6798, "stream")


def report():
    v = io.load(sim.mass.previous.score.channel.DEST, PINS[6412])
    d = io.load(sim.mass.DEST, PINS[6441])
    w = sim.simulate(d, v["reverse"], seed=SEEDS[0])
    for key in ("observed", "damage", "rates"):
        w[key] = w[key][[2, 4]]
    ticket = np.broadcast_to(w["ticket"], (4, 2, 16, 720))
    w["time"] = earlier.select(ticket, SEEDS[1])[:2]
    np.testing.assert_array_equal(
        np.take_along_axis(ticket[:2], w["time"], axis=-1),
        np.broadcast_to(np.arange(48), w["time"].shape),
    )
    v = io.load(earlier.DEST, PINS[6672])
    if np.array_equal(v["time"][:2], w["time"]):
        raise ValueError("Reused draw")
    return {
        "run": 6798,
        "registration": REG,
        "sources": [PINS[n] for n in (6412, 6441, 6566, 6672)],
        "seeds": SEEDS,
        "layout": "R6566 new independent draw for strong and irregular changes with common tickets and coins. Private clean channels and damage are kept out of the backbone packet. Time samples by condition, population, path and ticket.",
    }, w


if __name__ == "__main__":
    io.save(DEST, *report())
