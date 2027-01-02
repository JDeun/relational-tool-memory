"""Use only after the adaptive raw capture is sealed on the research branch."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_adaptive import ARMS, REG, draws


def validate(raw):
    _, layout, order = draws()
    eq = np.testing.assert_array_equal
    eq(raw["layout"], layout)
    eq(raw["order"], order)
    for k in ("ns", "peak", "baseline", "scores", "pick", "extra", "joint", "repeat"):
        val = raw[k]
        expected = (
            (2, 4, 4, 8)
            if k == "scores"
            else ((2, 4, 4) if k in ("ns", "peak", "baseline") else (4, 4))
        )
        if val.shape != expected or not np.isfinite(val).all():
            raise ValueError(k)
        if k not in ("scores", "pick", "repeat") and (val <= 0).any():
            raise ValueError(k)
    if (raw["peak"] < raw["baseline"]).any() or (raw["joint"] < raw["peak"][0]).any():
        raise ValueError("Memory")
    score = raw["scores"]
    ix = np.argmin(abs(score[0]), axis=2)
    eq(ix, raw["pick"])
    row, batch = np.indices((4, 4))
    expected = score[1, row, batch, ix]
    eq(raw["repeat"] > 0, expected > 0)
    adapted = score[0].copy()
    adapted[row, batch, ix] = raw["repeat"]
    return np.stack((score[0], score[1], adapted))


def evaluate(raw, labels):
    scores = validate(raw)
    hits = (scores > 0) == labels
    ns = np.concatenate((raw["ns"], (raw["ns"][0] + raw["extra"])[None]))
    peak = np.concatenate((raw["peak"], raw["joint"][None]))
    allocation = peak.max(-1)
    count = hits.sum((-2, -1))
    wall = ns.sum(-1) / 1e9
    per = np.divide(wall, count, out=np.full_like(wall, np.inf), where=count > 0)
    ok = (
        (count[2] >= count[1])
        & (wall[2] <= 0.9 * wall[1])
        & (allocation[2] <= 1.01 * allocation[1])
    )
    win = (count[2, 3] > count[2, 1:3]) & (per[2, 3] <= per[2, 1:3])
    return {
        "hits": count,
        "seconds": wall,
        "perCorrect": per,
        "peakMiB": allocation / 2**20,
        "rerunPercentSaved": 100 * (1 - wall[2] / wall[1]),
        "kept": ok,
        "beatsDirect": win,
        "rescued": (hits[2] & ~hits[0]).sum((-1, -2)),
        "harmed": (hits[0] & ~hits[2]).sum((-1, -2)),
        "internal": ok[3] & win.all(),
    }


def report(folder, digest):
    path = folder / "adaptive.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if (
        info["registration"] != REG
        or tuple(info["arms"]) != ARMS
        or info["fit"]
        != "f2e3fcaf8bdff7f22bed2c4fcfa138a341298513b3429afc7fbe4c039f1bff85"
        or info["inputs"]
        != "54ce38dcd660863894bde209ac15acac46ece76ea9da79c67f1fb5944cfcf008"
    ):
        raise ValueError("Unregistered adaptive inputs")
    flip, layout, _ = draws()
    labels = (layout % 2) == flip[layout // 4]
    return evaluate(raw, labels)


if __name__ == "__main__":
    results = report(Path(sys.argv[1]), sys.argv[2])
    print(
        json.dumps(
            {key: v.tolist() for key, v in results.items()},
            sort_keys=True,
            allow_nan=False,
        )
    )
