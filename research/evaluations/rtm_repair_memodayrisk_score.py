"""R8444. Execute sealed risk-sensitive trees with two actual diagnostic reads."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodayrisk_data as data
import rtm_repair_memomatrix_data as sql
from rtm_repair_memodayrisk_grade import grade
from rtm_repair_memodaytree_store import _PROBE, _install


def query(seed, d, plans):
    n = len(d["a"])
    if (
        plans.shape != (2, n, 4, 2, 5)
        or plans.dtype.kind not in "iu"
        or not np.isin(plans, np.arange(4)).all()
        or (plans[..., 0:1] == plans[..., 1:]).any()
    ):
        raise ValueError("Expected two distinct diagnostic products")
    transcript = np.empty((2, n, 4, 4, 2, 4), dtype=np.int8)
    calls = 0
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed, d["a"], d["h"])

        def ask(fork, row, sku):
            nonlocal calls
            if sku not in range(4):
                raise ValueError("Non-diagnostic SKU")
            ((reply,),) = db.execute(_PROBE, (fork, row, int(sku))).fetchall()
            if reply not in range(4):
                raise ValueError("Unexpected delivery response")
            calls += 1
            return reply

        for m, row, f, p, c in np.ndindex(transcript.shape[:-1]):
            questions = plans[m, row, p, c]
            first = questions[0]
            r = ask(f, row, first)
            follow = questions[1 + r]
            s = ask(f, row, follow)
            transcript[m, row, f, p, c] = first, r, follow, s
    if calls != 2 * 2 * n * 4 * 4 * 2:
        raise AssertionError("Wrong intervention count")
    return transcript


def choose(d, plan, transcript):
    n = len(d["a"])
    m = np.arange(2)[:, None, None, None, None]
    row = np.arange(n)[None, :, None, None, None]
    idx = (m, row, *np.moveaxis(transcript, -1, 0))
    output = np.empty((*transcript.shape[:-1], 6), dtype=np.int8)
    output[..., :3] = plan["predictions"][idx]
    output[..., 3] = plan["best"][idx]
    output[..., 4] = d["h"][np.arange(n), d["item"]][None, :, None, None, None]
    output[..., 5] = plan["off"][:, :, None, None, None]
    return output


def report():
    d, plan = data.read(8440), data.read(8443)
    log = query(844001, d, plan["questions"])
    choice = choose(d, plan, log)
    n = len(d["a"])
    world = sql.simulate(844001, n, True)
    target = world["y"][np.arange(n), :, d["item"]]
    special = (
        d["h"][np.arange(n), d["item"]]
        != world["a"][np.arange(n), world["b"], d["item"]]
    )
    return {
        "run": 8444,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8440, 8443)],
        "models": data.MODELS,
        "seeds": [844001, 844404],
        "sqlite": sqlite3.sqlite_version,
        "arms": ("internal", "external", "direct", "uniformBayes", "archived", "off"),
        "contrasts": ("floor", "mean", "samePlanBest", "allPlansBest"),
        "layout": "Choices by model, account, matched future, planner, criterion and reader. Each transcript holds first SKU, first reply, second SKU, second reply. Rate replaces matched fork with retention environment LL, LH, HL, HH and pools over accounts.",
    }, {
        "log": log,
        "choice": choice,
        "target": target,
        "exception": special,
        **grade(choice, target),
    }


if __name__ == "__main__":
    data.io.save(data.file(8444, "score"), *report())
