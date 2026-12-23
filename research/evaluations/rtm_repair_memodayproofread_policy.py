"""R8884. Allocate eight additional checks before issuing any of them."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodaybulletin_data as bulletin
import rtm_repair_memodayproofread_data as data
import rtm_repair_memodayridgegate_data as trained
from rtm_repair_memodayridgegate_fit import group
from rtm_repair_memodaytransfer_service import _PROBE, _install


def allocate(priority, seed):
    if priority.shape != (64,) or not ((priority >= 0) & (priority <= 1)).all():
        raise ValueError("Expected a probability for each original source choice")
    rng = np.random.default_rng(seed)
    selected = np.zeros(64, dtype=np.int64)
    for start in range(0, 64, 8):
        idx = start + rng.permutation(8)
        selected[idx[priority[idx].argmin()]] = 1
    return selected


def recheck(choice, selected, ask):
    if (
        not np.isin(selected, [0, 1]).all()
        or not (selected.reshape(8, 8).sum(1) == 1).all()
    ):
        raise ValueError("Expected eight checks, one in each block")
    out = choice.copy()
    probe = np.full((64, 3), -1, dtype=np.int64)
    for i in np.flatnonzero(selected).tolist():
        row = ask(i)
        if row is None or row[0] == row[1] or row[2] not in row[:2]:
            raise ValueError("Ambiguous reply")
        probe[i] = row
        out[i] = int(row[1] == row[2])
    return probe, out


def report():
    priority = trained.read(8880)["weight"][group(bulletin.read(8873))]
    choice = bulletin.read(8874)["choice"]
    selected = allocate(priority, 888401)
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, bulletin.SEED)
        probe, corrected = recheck(
            choice, selected, lambda i: db.execute(_PROBE, (i,)).fetchone()
        )
    return {
        "run": 8884,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (8873, 8874, 8880)],
        "seed": 888401,
        "layout": "Initial and corrected tool, prior probability of being correct, binary mask and raw SQL probe for eight clean audits. Unqueried fields are -1.",
    }, {
        "priority": priority,
        "choice": choice,
        "selected": selected,
        "probe": probe,
        "corrected": corrected,
    }


if __name__ == "__main__":
    data.io.save(data.file(8884, "policy"), *report())
