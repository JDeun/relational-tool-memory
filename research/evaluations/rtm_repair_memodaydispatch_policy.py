"""R9083. Re-execute a fixed diagnostic input without observing any report label."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodaydispatch_data as data


def probe(source, chosen):
    if (
        source.shape != (64,)
        or chosen.shape != (2, 8)
        or not np.isin(source, [0, 1]).all()
    ):
        raise ValueError("Bad simulator inputs")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE dispatcher (job INTEGER PRIMARY KEY, switched INTEGER NOT NULL)"
        )
        db.executemany(
            "INSERT INTO dispatcher VALUES (?,?)", enumerate(source.tolist())
        )
        db.commit()
        db.execute("PRAGMA query_only=ON")
        # In this simulated tool the known input 0 goes through a binary switch.
        sql = "SELECT (switched + ?) % 2 FROM dispatcher WHERE job=?"
        return np.array(
            [
                [db.execute(sql, (0, int(i))).fetchone()[0] for i in row]
                for row in chosen
            ]
        )


def route(past, d, ids, bits, share):
    if len(np.unique(ids)) != len(ids) or len(bits) != len(ids) or len(ids) == 0:
        raise ValueError("Need distinct observed addresses")
    out = past.copy()
    group = np.ones_like(past)
    if share:
        distance = d[:, ids]
        best = distance.argmin(1)
        out ^= (bits ^ past[ids])[best]
        group[distance.min(1) <= 7] = 2
    out[ids] = bits
    group[ids] = 0
    return out, group


def evaluate(panel, erased, choice, confidence, source):
    slots = np.arange(64)
    result = np.empty((2, 8, 64, 4), np.int8)
    for m in range(2):
        for a in range(4):
            result[m, a] = panel[m, 0, confidence[a], choice[a], slots]
        for a in (1, 2):
            result[m, 3 + a] = panel[m, a, confidence[0], choice[0], slots]
        result[m, 6] = erased[m]
        result[m, 7] = panel[m, 1, 0, source, slots]
    return result


def simulate(obs, learned):
    shape = obs["source"].shape[:-1]
    replies = np.empty((*shape, 2, 8), int)
    choice = np.empty((*shape, 4, 64), int)
    confidence = np.empty_like(choice)
    pred = np.empty((*shape, 2, 8, 64, 4), np.int8)
    for w, c, t in np.ndindex(shape):
        past = obs["past"][w]
        if not np.array_equal(obs["screen"][w], 1 - past):
            raise ValueError("Not a matched conflict")
        ids = learned["chosen"][w]
        bits = probe(obs["source"][w, c, t], ids)
        replies[w, c, t] = bits
        for method, branch in enumerate((0, 0, 1)):
            choice[w, c, t, method], confidence[w, c, t, method] = route(
                past, learned["distance"][w], ids[branch], bits[branch], method != 1
            )
        choice[w, c, t, 3] = past
        confidence[w, c, t, 3] = 1
        pred[w, c, t] = evaluate(
            obs["panel"],
            obs["erased"],
            choice[w, c, t],
            confidence[w, c, t],
            obs["source"][w, c, t],
        )
    return {
        "choice": choice,
        "confidence": confidence,
        "replies": replies,
        "pred": pred,
    }


def report():
    return {
        "run": 9083,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9081, 9082)],
        "arms": data.ARMS,
        "layout": "Simulator queries on two sets of 8, reused by all methods at equal probe cost. Pred by layout, condition, twin, backbone, arm, address and report. Source used only by simulator and privileged control.",
    }, simulate(data.read(9081), data.read(9082))


if __name__ == "__main__":
    data.io.save(data.file(9083, "policy"), *report())
