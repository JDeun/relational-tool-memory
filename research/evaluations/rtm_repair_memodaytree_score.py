"""R8438. Intervene twice, forecast on the sealed tree, then unseal the target."""

import sqlite3

import numpy as np
import rtm_repair_memodaytree_data as data
import rtm_repair_memomatrix_data as sql
from rtm_repair_memodaytree_grade import grade
from rtm_repair_memodaytree_store import execute


def choose(d, plan, observations):
    probes, replies = observations["probes"], observations["replies"]
    i, j = probes[..., 0], probes[..., 1]
    r, s = replies[..., 0], replies[..., 1]
    if (i == j).any() or not all(
        np.isin(x, np.arange(4)).all() for x in (probes, replies)
    ):
        raise ValueError("Invalid probe or receipt")
    n = len(d["a"])
    m = np.arange(2)[:, None, None, None]
    row = np.arange(n)[None, :, None, None]
    p = np.arange(5)[None, None, None, :]
    if (i != plan["first"][:, :, None, :]).any() or (
        j != plan["second"][m, row, p, r]
    ).any():
        raise AssertionError("Departure from locked policy")
    addr = (m, row, i, r, j, s)
    selected = np.empty((2, n, 4, 5, 6), dtype=np.int8)
    selected[..., :3] = plan["predictions"][addr]
    selected[..., 3] = plan["best"][addr]
    selected[..., 4] = d["h"][np.arange(n), d["item"]][None, :, None, None]
    selected[..., 5] = plan["off"][:, :, None, None]
    return selected


def report():
    d, plan = data.read(8434), data.read(8437)
    observations = execute(843401, d["a"], d["h"], plan["first"], plan["second"])
    choice = choose(d, plan, observations)
    # Separate read of the matched futures only after every action is fixed.
    n = len(d["a"])
    refs = sql.simulate(843401, n, True)
    row = np.arange(n)
    for k in ("a", "h"):
        np.testing.assert_array_equal(refs[k], d[k])
    target = refs["y"][row, :, d["item"]]
    special = d["h"][row, d["item"]] != d["a"][row, refs["b"], d["item"]]
    return {
        "run": 8438,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8434, 8437)],
        "models": data.MODELS,
        "sqlite": sqlite3.sqlite_version,
        "seeds": [843401, 843804],
        "arms": ("internal", "external", "direct", "bayes", "archived", "off"),
        "plans": ("greedy", "bayes", "internal", "external", "direct"),
        "contrasts": (
            "greedyInternal",
            "bayesPlanInternal",
            "off",
            "samePlanBest",
            "allPlansBest",
        ),
        "layout": "Choice by model, account, matched fork, plan, reader. Fork order: same/revoke, same/retain, switch/revoke, switch/retain. Paired resampling by account.",
    }, {
        **observations,
        "choice": choice,
        "target": target,
        "exception": special,
        **grade(choice, target, special),
    }


if __name__ == "__main__":
    data.io.save(data.file(8438, "score"), *report())
