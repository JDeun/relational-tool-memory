"""Cross the untouched inputs with both options, preserving actual intervention order."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_grid_call as calls
import rtm_repair_memodaydory_grid_collect as collect
import rtm_repair_memodaydory_recap_study as training
from rtm_repair_memodaydory_grid_fit import fit
from rtm_repair_memodaydory_grid_memory import signals

SOURCE = "092f9253ddfe2172cb30501faf052359966600ea285ece5c5b9df4b77a46bce4"
REC = "rtm-dory2-recap-b8b39fafc"
TRAIN = "rtm-dory2-grid-train-6799c5584"
SEAL = "20a04f006075a234839a5b143f0788f020c49f53967f1e74695b983a523efe1c"
SUPPORT = "9ad6afd08b450338457bac102f0182576637cf03a0f0609a9e3d80ab60b2a0bf"


def weights(root):
    old, _, y, lengths = training.inputs(root / REC, SOURCE)
    path = root / TRAIN / "recap.json"
    raw = io.load(path, SEAL)
    meta = json.loads(path.read_text())
    if not meta.pop("torch") or meta != {
        **collect.expected(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Wrong training path")
    h = raw["states"]
    if (
        set(raw) != {"states", "lengths"}
        or h.shape != (2, 8, 3, 8, 3072)
        or h.dtype != np.float32
        or not np.isfinite(h).all()
        or not np.array_equal(raw["lengths"], lengths)
    ):
        raise ValueError("Wrong historical anchors")
    p = training.row_order(training.arrangement()[1])
    a, b, c = [
        np.stack([panel[:, j].reshape(64, 3072)[p] for panel in h], axis=1).reshape(
            8, 16, 3072
        )
        for j in range(3)
    ]
    if c.tobytes() != old[1].tobytes():
        raise ArithmeticError("Layer 20 changed")
    return fit(a, b, y, old)


def assemble(data):
    flip, layout = calls.layout()
    table = {}
    pick = np.empty((8, 2), dtype=np.int64)
    conditional = np.empty((8, 2, 2))
    for t, schedule in enumerate(calls.draw()):
        rows = calls.evidence(data, t)
        for i, x in enumerate(schedule["held"]):
            s = signals(rows, x)
            if not np.array_equal(s["q"], s["restored"]):
                raise ArithmeticError("Non-reversible posterior")
            s["recent"] = np.array([r[2] for r in rows[-2:]], bool)
            k = int(np.argmax(s["variance"]))
            pick[t, i] = k
            joint = s["joint"].T if k else s["joint"]
            conditional[t, i] = joint[:, 1] / joint.sum(axis=1)
            table[t, i] = s
    arrays = {
        k: np.stack([table[t, i][k] for t, i in np.ndindex(8, 2)]).reshape(
            8, 2, *v.shape
        )
        for k, v in s.items()
    }

    def physical(v):
        return np.asarray(
            [
                v[int(code // 4), int(code // 2 % 2), int(flip[code // 4]) ^ k]
                for code in layout.ravel()
                for k in range(2)
            ]
        ).reshape(8, 8)

    panel = {k: physical(v) for k, v in arrays.items() if k not in ("joint", "mass")}
    items = []
    schedules = calls.draw()
    for code in layout.ravel():
        t = int(code // 4)
        s = calls.SPECS[t]
        x = schedules[t]["held"][int(code // 2 % 2)]
        reports = [
            f"{s['name']}, {s['settings'][int(flip[t]) ^ k]}. Now: {s['inputs'][x]}."
            for k in (0, 1)
        ]
        items.append([s["question"][int(code % 2)], *reports])
    return {
        **panel,
        "mass": arrays["mass"],
        "joint": arrays["joint"],
        "conditional": conditional,
        "pick": pick,
        "flip": flip,
        "layout": layout,
        "text": np.asarray(items),
    }


def panel(folder):
    if calls.sha(folder / "third.json") != SUPPORT:
        raise ValueError("Changed history")
    return assemble(calls.load(folder, "pilot"))


def create(folder):
    for name, source in (
        ("heads", weights(folder.parent)),
        ("questions", panel(folder)),
    ):
        p = folder / (name + ".npz")
        with p.open("xb") as f:
            np.savez(f, **source)
        print(name, io.sha(p))


if __name__ == "__main__":
    create(Path(sys.argv[1]))
