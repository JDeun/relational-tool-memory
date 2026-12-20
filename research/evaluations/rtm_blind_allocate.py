"""R6029. Allocate one extra probe per eight targets before observing either branch."""

import numpy as np
import rtm_blind_score as s

d = s.d
REG = "a8266a1c93151c1f7309368cf8d9ee365e6504b2"
DEST = d.file(6029, "allocate-plan")
ARMS = (
    "internal",
    "conditional",
    "odds",
    "sameInspection",
    "alwaysDirect",
    "alwaysInternal",
    "memory",
    "fixed",
    "ignore",
    "priority",
)


def decide(cost, agree):
    if (
        cost.shape != (2, 10, 2, 4, 192, 4)
        or agree.shape != (2, 48)
        or not np.isfinite(cost).all()
        or not np.all((agree >= 0) & (agree <= 1))
    ):
        raise ValueError("Wrong expected costs or agreement")
    # Estimate P(B positive | M). Symmetry leaves only the agreement rate to learn.
    is_positive = np.tile([False, False, True, True], 48)
    probability = agree.repeat(4, axis=1)
    chance = np.where(is_positive, probability, 1 - probability)[:, None, None, :, None]
    local = (7 * cost[:, 5, 0] + 0.12) / 8
    branches = cost[:, [0, 2, 3]]
    shared = (1 - chance) * branches[:, :, 0] + chance * branches[:, :, 1] + 0.06 / 8
    gate = shared + 1e-12 < local[:, None]
    risk = cost[:, 7].mean((0, 1, 2, 3))
    top = np.isclose(risk, risk.max(), rtol=0, atol=1e-12)
    # Even a single highest-cost family has 96 available slots.
    focus = top * (80 / (96 * top.sum()))
    return {
        "chance": chance[:, 0, 0, :, 0],
        "local": local,
        "shared": shared,
        "gate": gate,
        "ignoreRisk": risk,
        "priority": focus,
    }


def report():
    rows = d.io.load(s.plan.feed.obs.DEST, d.PINS[6022])
    v = d.io.load(s.plan.DEST, d.PINS[6026])
    agree = (1 + (rows["past"] == rows["signal"]).sum(-1)) / 18
    return {
        "run": 6029,
        "registration": REG,
        "sources": [d.PINS[n] for n in (6022, 6026)],
        "arms": ARMS,
        "layout": "Gate: model, internal/conditional/odds, history, history-memory-event index, family. Gate and costs have no axis for a realized probe.",
    }, decide(v["planned"], agree)


if __name__ == "__main__":
    d.io.save(DEST, *report())
