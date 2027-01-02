"""R9641. Seal both observed schedules and reader assignments."""

import numpy as np
import rtm_repair_memodaycausedp_data as m
from rtm_repair_memodaycausewrite_routes import classify
from rtm_repair_memodayresolve_policy import choose

READERS = (0, 3, 4)


def decisions(bank):
    choices = [
        choose(bank["old"], *(bank[k][..., i, :] for k in ("site", "reply", "prob")))
        for i in range(2)
    ]
    ticks = np.stack([a["ticks"][0] // 4 for a in choices])
    cause = np.stack([classify(a["groups"]) for a in choices])
    prior = np.stack([a["ticks"][2] // 4 for a in choices])
    return {"ticks": ticks, "cause": cause, "prior": prior}


def report():
    return {
        "run": 9641,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9624, 9631, 9639, 9640)],
        "arms": READERS,
        "layout": "R9624 and R9631 fixed response grids. Plan, history, error sharing, twin, phase, site. All readers use identical evidence. No answers joined.",
    }, decisions(m.read(9640))


if __name__ == "__main__":
    m.io.save(m.file(9641, "policy"), *report())
