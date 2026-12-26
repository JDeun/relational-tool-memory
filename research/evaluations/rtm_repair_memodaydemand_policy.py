"""R9163. Share eight observations, then let each demand policy query one site."""

import numpy as np
import rtm_repair_memodaydemand_data as data
import rtm_repair_memodayninth_data as old
import rtm_repair_memodayquerysign_data as source
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodayninth_policy import _decide
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_route import discover, inspect
from rtm_repair_memodaywal_service import Service

SEED = 9163000
DEMAND_SEED = 916303


def _weights(index):
    """Assign heavy demand to disjoint groups of actual site IDs."""
    ids = np.random.default_rng([DEMAND_SEED, index]).permutation(32)
    weight = np.ones((2, 32), dtype=int)
    weight[0, ids[:4]] = 9
    weight[1, ids[4:8]] = 9
    return weight


def _choices(table, gain, ranked):
    """Select ninth ranks using only the prefix table and the demand estimates."""
    p = table["posterior"]
    current, stale = ranked
    scores = np.stack(
        [
            gain.sum(axis=-1),
            gain @ current,
            current * np.minimum(p, 1 - p),
            gain @ stale,
        ],
        axis=1,
    )
    seen = np.zeros_like(p, dtype=bool)
    np.put_along_axis(seen, table["ranks"], True, axis=1)
    # Argmax visits candidate ranks in the order recovered from history.
    return np.where(seen[:, None], -np.inf, np.round(scores, 12)).argmax(axis=-1)


def simulate(table, plan, values, bank):
    gain = values["gain"]
    if gain.shape != (256, 32, 32) or not np.isfinite(gain).all():
        raise ValueError("Expected one finite gain per path, probe and target rank")
    worlds = [world(SEED + i) for i in range(64)]
    order = np.stack([discover(history) for history, _ in worlds])
    change = np.stack([maps for _, maps in worlds])
    weight = np.stack([_weights(i) for i in range(len(worlds))])
    past = (direction(bank)[0, 0, ::2] > 0).astype(int)
    shape = change.shape[:-1]
    code = np.empty(shape, np.int16)
    log = np.empty((*shape, 8, 3), np.int16)
    extra = np.empty((*shape, 4, 2), np.int16)
    decision = np.empty((*shape, 5, 32), np.int8)
    powers = 1 << np.arange(7, -1, -1)
    with Service(bank["left"][0, ::2], past) as db:

        def query(sites):
            return np.asarray(db.observe(sites, fresh=True)) ^ past[sites]

        for i, sites in enumerate(order):
            choices = _choices(table, gain, weight[i][:, sites])
            for regime, case in np.ndindex(shape[1:]):
                loc = (i, regime, case)
                db.stage(change[loc])
                _, record = inspect(sites, query, 0)
                key = int(record[:, 1] @ powers)
                if not np.array_equal(record[:, 0], sites[table["ranks"][key]]):
                    raise ValueError("Queries diverged from the frozen prefix")
                code[loc] = key
                log[loc] = record
                out = decision[loc]
                out[0, sites] = _decide(table["posterior"][key])
                # Equal choices still require separate reads on the same revision.
                for arm, rank in enumerate(choices[key]):
                    site = int(sites[rank])
                    if site in record[:, 0]:
                        raise ValueError("Ninth query repeated a prefix site")
                    bit = int(query([site])[0])
                    extra[loc + (arm,)] = site, bit
                    out[arm + 1, sites] = _decide(plan["after"][key, rank, bit])
    return {
        "order": order,
        "weight": weight,
        "change": change,
        "code": code,
        "log": log,
        "extra": extra,
        "decision": decision,
    }


def report():
    return {
        "run": 9163,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9128, 9134, 9155, 9162)],
        "seed": SEED,
        "demandSeed": DEMAND_SEED,
        "regimes": old.table.REGIMES,
        "arms": data.ARMS,
        "layout": (
            "History, regime and map. Order maps ranks to site IDs. Current and stale "
            "weights, changes and decisions use site order. The shared log records "
            "site, change bit and round. Code packs replies most significant first. "
            "Each arm after stop records its own ninth site and change bit."
        ),
    }, simulate(
        old.table.read(9128), old.read(9134), data.read(9162), source.read(9155)
    )


if __name__ == "__main__":
    data.io.save(data.file(9163, "policy"), *report())
