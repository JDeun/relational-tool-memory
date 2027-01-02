"""R8658. Private mechanism and current labels stay outside the capture."""

import sqlite3

import numpy as np
import rtm_repair_memodaystatus_data as data
from rtm_repair_memodaystatus_sql import generate

SEED = 865702


def report():
    public, _ = generate(SEED, 32)
    source = data.prior.read(8642)
    for model in data.MODELS:
        key = model + "_internal_v"
        public[key] = source[key]
    # Only the 128 training rules have labels. Each is observed at all four states.
    target = np.tile(np.array([[1, 0], [-1, 0], [0, 1], [0, -1]]), (32, 1))
    public["trainY"] = target @ np.array(data.GRID).T
    return {
        "run": 8658,
        "registration": data.REG,
        "sources": [data.PINS[8642]],
        "sqlite": sqlite3.sqlite_version,
        "seed": SEED,
        "layout": "Day receipts and two candidate dates. Four signed source labels per training notice. Earlier frozen date writers.",
    }, public


if __name__ == "__main__":
    data.io.save(data.file(8658, "extra"), *report())
