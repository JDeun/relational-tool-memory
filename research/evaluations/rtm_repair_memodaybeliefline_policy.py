"""R9129. New WAL observations. Decisions may use only each path's own eight replies."""

import numpy as np
import rtm_repair_memodaybeliefline_data as data
import rtm_repair_memodayreflect_data as source
from rtm_repair_memodaywal_data import layout
from rtm_repair_memodaywal_route import discover, inspect
from rtm_repair_memodaywal_service import Service


def world(seed):
    history, other = layout(seed)
    rng = np.random.default_rng([seed, 2])
    extra = other[0].copy()
    for i in range(32):
        sites = rng.choice(32, size=2, replace=False)
        extra[i, sites] ^= 1
        extra[i + 32, sites] ^= 1
    return history, np.concatenate([other, extra[None]])


def simulate(table, fit, previous):
    worlds = [world(9129000 + i) for i in range(16)]
    history, change = map(np.stack, zip(*worlds, strict=True))
    past = (previous["direction"][0, 0, ::2] > 0).astype(int)
    order = np.stack([discover(row) for row in history])
    log = np.empty((*change.shape[:-1], 8, 3), np.int16)
    initial = np.empty_like(change)
    with Service(fit["left"][0, ::2], past) as db:

        def query(sites):
            return np.array(db.observe(sites, fresh=True)) ^ past[sites]

        for loc in np.ndindex(change.shape[:-1]):
            db.stage(change[loc])
            initial[loc] = db.observe(list(range(32)), fresh=False)
            _, log[loc] = inspect(order[loc[0]], query, 0)
    code = log[..., 1] @ (1 << np.arange(7, -1, -1))
    ids = np.arange(len(worlds))[:, None, None, None]
    ranks = table["ranks"][code]
    np.testing.assert_array_equal(log[..., 0], order[ids, ranks])
    inverse = np.argsort(order, axis=1)

    def reorder(x):
        return np.take_along_axis(
            x, inverse.reshape((len(worlds),) + (1,) * (x.ndim - 2) + (32,)), axis=-1
        )

    prob = reorder(table["posterior"][code])
    decision = reorder(table["candidate"][code])
    levels = np.rint(np.round(4 * (1 - 2 * prob), 12)).astype(np.int8)
    return {
        "history": history,
        "change": change,
        "order": order,
        "initial": initial,
        "past": past,
        "log": log,
        "code": code,
        "prob": prob,
        "levels": levels,
        "decision": decision,
    }


def report():
    return {
        "run": 9129,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9121, 9124, 9128)],
        "seed": 9129000,
        "regimes": data.REGIMES,
        "layout": "Sixteen new layouts, four regimes and 64 complementary maps. Bits are positive service answers relative to historical actions. Eight sites in three waves. Levels are historical trust in integer quarters from -4 to +4. Extra two-flip case is absent from the three-hypothesis posterior.",
    }, simulate(data.read(9128), source.read(9119), source.read(9121))


if __name__ == "__main__":
    data.io.save(data.file(9129, "policy"), *report())
