"""Fresh eight-read SQLite decisions. No model targets or inference outputs."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodaydory_sentinelmath import certificate
from rtm_repair_memodaydory_sentinelmeasure import controls, measure

REG = "ce0b7ded4daafcbfe42a91d7bfcb7afe30a30c92"
METHODS = ("past", "eight", "source", "linked", "unlinked", "reversed")
PAIRED = "9ae16485e0637f2604d5c62ddceacd9557e81ae6d4164fcabed71c5aad952764"


def capture(folder):
    from rtm_repair_memodaycopyplan_data import read
    from rtm_repair_memodaycopyplan_measure import inputs, policies
    from rtm_repair_memodayscalelog_data import read as route

    dest = folder / "capture.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError("Use an empty output directory")
    exact = certificate()
    bank = inputs(route(9329)["route"], 976501)
    bank["sentinel"] = controls(len(bank["old"]))
    observed = measure(bank, *policies(read(9668)))
    for name in ("site", "copy", "reply", "pred"):
        x = observed[name]
        np.testing.assert_array_equal(x[:, :, :, :2], x[:, :, :, 2:])
    meta = {
        "registration": REG,
        "sources": [PINS[9329], PINS[9668]],
        "paired": PAIRED,
        "sqlite": sqlite3.sqlite_version,
        "seeds": [976501, 976502, 976503, 976504],
        "arms": METHODS[1:],
        "exact": exact,
        "layout": "History, copy mode, twin, phase, reader, site or probe. pred is a frozen direction per site. Timing wall and process ns for eight queries including decision. All stored endpoint pairs cross every site in both orientations.",
    }
    io.save(dest, meta, {**bank, **observed})


def load(folder, digest):
    path = folder / "capture.json"
    raw = io.load(path, digest)
    m = json.loads(path.read_text())
    if (
        m["registration"] != REG
        or m["paired"] != PAIRED
        or tuple(m["arms"]) != METHODS[1:]
        or m["sources"] != [PINS[9329], PINS[9668]]
        or m["seeds"] != [976501, 976502, 976503, 976504]
        or m["exact"] != certificate()
        or len(raw["old"]) != 512
    ):
        raise ValueError("Unexpected registration or measurements")
    return raw


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
