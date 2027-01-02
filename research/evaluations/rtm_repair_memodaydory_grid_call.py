"""Paired acquisition. Each call has a unique key and a committed predecessor."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_grid_text as text
import rtm_repair_memodaydory_grid_values as values
from rtm_repair_memodaydory_grid_bayes import posterior

REG = "6799c5584b41df6bda200183f62d6644d9126258"
SPECS = (*text.SPECS, *values.SPECS)
STAGES = ("draw", "first", "plan1", "second", "plan2", "third", "pilot", "targets")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw():
    rng = np.random.default_rng(int(REG[:8], 16))
    schedules = []
    for _ in range(8):
        p = rng.permutation(8).tolist()
        test = [p[0], p[0] ^ 7]
        train = [x for x in p if x not in test]
        schedules.append({"held": test, "initial": train[:4], "remaining": train[4:]})
    return schedules


def layout():
    rng = np.random.default_rng(990101)
    return rng.integers(0, 2, size=8), rng.permutation(32).reshape(8, 4)


def evidence(data, t):
    return [
        (r["x"], r["k"], r["y"])
        for stage in ("first", "second", "third")
        if stage in data
        for r in data[stage]
        if r["t"] == t
    ]


def plan(data):
    out = []
    for t, spec in enumerate(draw()):
        rows = evidence(data, t)
        forecasts = []
        for x in spec["remaining"]:
            if any(r[0] == x for r in rows):
                continue
            details = posterior(rows, x)
            forecasts.append(dict(x=x, **{k: v.tolist() for k, v in details.items()}))
        index = max(range(len(forecasts)), key=lambda i: sum(forecasts[i]["variance"]))
        out.append({"x": forecasts[index]["x"], "forecasts": forecasts})
    return out


def keys(stage, data, folder):
    if stage == "first":
        return [
            (t, x, k)
            for t, d in enumerate(draw())
            for x in d["initial"]
            for k in range(2)
        ]
    if stage in ("second", "third"):
        return [
            (t, d["x"], k)
            for t, d in enumerate(data["plan1" if stage == "second" else "plan2"])
            for k in range(2)
        ]
    if stage not in ("pilot", "targets"):
        raise ValueError(stage)
    with np.load(folder / "questions.npz", allow_pickle=False) as panel:
        chosen = panel["pick"]
    if chosen.shape != (8, 2) or not np.isin(chosen, [0, 1]).all():
        raise ValueError("Bad option")
    return [
        (t, x, int(chosen[t, i]) ^ int(stage == "targets"))
        for t, spec in enumerate(draw())
        for i, x in enumerate(spec["held"])
    ]


def load(folder, end=None):
    data = {}
    for i, stage in enumerate(STAGES[: STAGES.index(end) if end else len(STAGES)]):
        obj = json.loads((folder / (stage + ".json")).read_text())
        if obj["metadata"] != meta(stage, folder):
            raise ValueError("Broken chain")
        rows = obj["data"]
        if stage in ("draw", "plan1", "plan2"):
            if rows != (draw() if i == 0 else plan(data)):
                raise ValueError("Changed plan")
        else:
            if [(r["t"], r["x"], r["k"]) for r in rows] != keys(
                stage, data, folder
            ) or any(type(r["y"]) != bool or type(r["raw"]) != str for r in rows):
                raise ValueError("Wrong observations")
        data[stage] = rows
    return data


def meta(stage, folder):
    index = STAGES.index(stage)
    prev = sha(folder / (STAGES[index - 1] + ".json")) if index else None
    result = {"registration": REG, "stage": stage, "previous": prev}
    if index >= 6:
        result["blind"] = sha(folder / "pass.json")
        if json.loads((folder / "pass.json").read_text())["questions"] != sha(
            folder / "questions.npz"
        ):
            raise ValueError("Changed questions")
    return result


def acquire(t, x, k):
    raw, y = (text if t < 4 else values).run(t % 4, x, k)
    if not isinstance(y, (bool, np.bool_)) or not isinstance(raw, str):
        raise TypeError("Invalid observation")
    return {"t": t, "x": x, "k": k, "raw": raw, "y": bool(y)}


def stage_write(folder, stage):
    folder.mkdir(exist_ok=True)
    data = load(folder, stage)
    metadata = meta(stage, folder)
    with (folder / (stage + ".json")).open("x") as f:
        if stage == "draw":
            rows = draw()
        elif stage in ("plan1", "plan2"):
            rows = plan(data)
        else:
            rows = [acquire(*key) for key in keys(stage, data, folder)]
        json.dump(
            {"metadata": metadata, "data": rows},
            f,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    stage_write(Path(sys.argv[1]), sys.argv[2])
