"""R8456. Open target days and stream regimes after loading frozen predictions."""

import sqlite3

import numpy as np
import rtm_repair_memodayblind_data as data
import rtm_repair_memodayflow_store as store
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodayblind_grade import grade
from rtm_repair_memodayblind_policy import ARMS
from rtm_repair_memodayflow_score import _regimes
from rtm_repair_memodaypair_plan import plan


def report():
    choice = data.read(8455)["choice"]
    seed, streams, length, switch, _, _ = data.TEST
    n = streams * length
    if (
        choice.shape != (len(data.MODELS), 3, n, len(ARMS))
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 3).any()
    ):
        raise ValueError("Missing or invalid frozen day predictions")

    public = data.read(8452)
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

    result = grade(choice, target, age)
    names = result.pop("contrasts")
    flags = result.pop("byModel")
    return {
        "run": 8456,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (8452, 8455)],
        "models": data.MODELS,
        "seeds": [seed, seed + 1, 845604],
        "sqlite": sqlite3.sqlite_version,
        "arms": ARMS,
        "contrasts": names,
        "layout": "Stream-major targets and historical exception flags. Age starts at zero and resets on each switch. Switch counts exclude stream origins. All three training seeds share the same streams.",
    }, {
        "target": target,
        "exception": exception,
        "state": state,
        "fork": fork,
        "age": age,
        **{key: np.asarray(v) for key, v in result.items()},
        **{key + "ByModel": np.asarray(v) for key, v in flags.items()},
    }


if __name__ == "__main__":
    data.io.save(data.file(8456, "score"), *report())
