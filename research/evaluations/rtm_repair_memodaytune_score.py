"""R8468. Reopen the held-out delivery streams after freezing all 24 readers."""

import sqlite3

import numpy as np
import rtm_repair_memodayflow_store as store
import rtm_repair_memodaytune_data as data
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodayflow_score import _regimes
from rtm_repair_memodaypair_plan import plan
from rtm_repair_memodaytune_grade import ARMS, CONTRASTS, SEED, SUBSETS, grade


def report():
    choice = data.read(8467)["choice"]
    seed, streams, length, switch, _, _ = data.TEST
    n = streams * length
    if (
        choice.shape != (len(data.MODELS), 3, n, len(ARMS))
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 3).any()
    ):
        raise ValueError("Missing or invalid frozen day predictions")

    public = data.read(8464)
    world = matrix.simulate(seed, n, True)
    fork, item, korean = store._schedule(*data.TEST)
    state, age = _regimes(seed, streams, length, switch)
    rows = np.arange(n)
    days = world["y"][rows, fork]
    target = days[rows, item]
    exception = world["h"][rows, item] != world["a"][rows, world["b"], item]

    tree = plan(world["a"], world["h"])
    first = tree["first"]
    second = tree["second"][rows, days[rows, first]]
    probes = np.column_stack((first, second))
    previous = np.roll(target, 1)
    previous[::length] = -1
    replay = {
        "a": world["a"],
        "h": world["h"],
        "item": item,
        "korean": korean,
        "probes": probes,
        "receipts": np.take_along_axis(days, probes, axis=1),
        "previous": previous,
    }
    for key, expected in replay.items():
        np.testing.assert_array_equal(public[key], expected, err_msg=key, strict=True)

    return {
        "run": 8468,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (8464, 8467)],
        "models": data.MODELS,
        "seeds": [seed, seed + 1, SEED],
        "sqlite": sqlite3.sqlite_version,
        "arms": ARMS,
        "subsets": SUBSETS,
        "contrasts": CONTRASTS,
        "layout": (
            "Counts by subset, backbone, seed and reader. Switched covers the first "
            "four orders after a change. Exact switch covers the change itself. "
            "Both exclude stream origins. Rates average three seeds. Contrasts "
            "subtract each comparator from the learned gate and resample intact streams."
        ),
    }, {
        "target": target,
        "exception": exception,
        "state": state,
        "fork": fork,
        "age": age,
        **grade(choice, target, age),
    }


if __name__ == "__main__":
    data.io.save(data.file(8468, "score"), *report())
