"""R9125. Hold an actual read snapshot open across a newer revision."""

import numpy as np
import rtm_repair_memodaywal_data as data
from rtm_repair_memodaywal_route import discover, inspect
from rtm_repair_memodaywal_service import Service


def run(obs):
    past = obs["past"]
    order = np.stack([discover(row) for row in obs["history"]])
    shape = obs["change"].shape[:-1]
    log = np.empty((*shape, 5, 8, 3), np.int16)
    decision = np.empty((*shape, 5, 32), np.int8)
    observed = np.empty_like(obs["change"])
    with Service(obs["codes"], past) as db:

        def probe(sites, fresh):
            return np.asarray(db.observe(sites, fresh=fresh)) ^ past[sites]

        for loc in np.ndindex(shape):
            db.stage(obs["change"][loc])
            observed[loc] = db.observe(list(range(32)), fresh=False)
            for arm in range(5):

                def ask(sites, live=arm != 3):
                    return probe(sites, live)

                k = (*loc, arm)
                decision[k], log[k] = inspect(order[loc[0]], ask, arm)
    return {"order": order, "observed": observed, "log": log, "decision": decision}


def report():
    return {
        "run": 9125,
        "registration": data.REG,
        "sources": [data.PINS[9124]],
        "arms": data.ARMS,
        "regimes": data.REGIMES,
        "layout": "Observed initial stale actions. Each diagnostic record is (address, answer XOR historical action, wave number). Decision predicts site-wise changes. SQL calls are grouped by wave and do not use hidden current ranks.",
    }, run(data.read(9124))


if __name__ == "__main__":
    data.io.save(data.file(9125, "policy"), *report())
