"""R8450. Open target days and stream regimes after loading frozen predictions."""

import sqlite3

import numpy as np
import rtm_repair_memodayflow_data as data
import rtm_repair_memodayflow_store as store
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodayflow_grade import grade
from rtm_repair_memodaypair_plan import plan

ARMS = (
    "internal",
    "external",
    "learnedDirect",
    "reset",
    "noFeedback",
    "wrong",
    "noEpisode",
    "noRelation",
    "frozen",
    "off",
    "archived",
    "static",
    "probesBayes",
    "fullBayes",
)


def _regimes(seed, streams, length, switch):
    """Reconstruct regime and elapsed steps, resetting age at each transition."""
    rng = np.random.default_rng(seed + 1)
    state = np.empty((streams, length), dtype=np.int64)
    age = np.zeros_like(state)
    state[:, 0] = rng.integers(2, size=streams)
    flips = rng.random((streams, length - 1)) < switch
    for t in range(1, length):
        change = flips[:, t - 1]
        state[:, t] = state[:, t - 1] ^ change
        age[:, t] = np.where(change, 0, age[:, t - 1] + 1)
    return state.ravel(), age.ravel()


def report():
    choice = data.read(8449)["choice"]
    seed, streams, length, switch, _, _ = data.TEST
    n = streams * length
    if (
        choice.shape != (len(data.MODELS), n, len(ARMS))
        or choice.dtype.kind not in "iu"
        or (choice < 0).any()
        or (choice > 3).any()
    ):
        raise ValueError("Missing or invalid frozen day predictions")

    public = data.read(8446)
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
        "run": 8450,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (8446, 8449)],
        "models": data.MODELS,
        "seeds": [seed, seed + 1, 845004],
        "sqlite": sqlite3.sqlite_version,
        "arms": ARMS,
        "contrasts": ("reset", "frozen", "noFeedback", "wrong", "off", "bestDirect"),
        "layout": "Stream-major targets and historical exception flags. Age starts at zero and resets on each switch. Early counts use age below four. Special counts use historical exceptions.",
    }, {
        "target": target,
        "exception": exception,
        "state": state,
        "fork": fork,
        "age": age,
        **grade(choice, target, exception, age),
    }


if __name__ == "__main__":
    data.io.save(data.file(8450, "score"), *report())
