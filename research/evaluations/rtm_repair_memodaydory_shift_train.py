"""Tool-held-out transfer diagnostics, then one fit on all historical transitions."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_recap_study as training
import rtm_repair_memodaydory_shift_call as calls
from rtm_repair_memodaydory_shift_fit import fit
from rtm_repair_memodaydory_shift_signal import SITES, direct, propose, scalar

HISTORY = "0db5dcb2563102fef67f09a238a609591db09b727868d9be8778af3c7863e062"
SOURCE = "092f9253ddfe2172cb30501faf052359966600ea285ece5c5b9df4b77a46bce4"
REC = "rtm-dory2-recap-b8b39fafc"


def physical(rows, i):
    flip, layout = calls.arrangement()
    result = np.zeros((8, 4, 2), bool)
    for (b, j), k in np.ndenumerate(layout):
        t, q = int(k // 4), int(k // 2 % 2)
        for s in (0, 1):
            result[b, j, s] = rows[t, i, s ^ int(flip[t])]["bits"][q]
    return result.reshape(8, 8)


def inputs(rows):
    flip, layout = calls.arrangement()
    panels = []
    for i in range(2):
        panel = []
        for code in layout.ravel():
            t = int(code // 4)
            spec = calls.SPECS[t]
            question = spec["questions"][int(code // 2 % 2)][int(code % 2)]
            reports = [
                f"{spec['name']}, {spec['settings'][s ^ int(flip[t])]}. Now: {spec['inputs'][i]}."
                for s in (0, 1)
            ]
            panel.append([question, *reports])
        panels.append(panel)
    return {
        "text": np.asarray(panels),
        "layout": layout,
        "e": np.where(physical(rows, 0), 1, -1).astype(np.int8),
    }


def prior(root):
    if SITES != training.collect.LAYERS:
        raise ValueError("Unexpected training endpoint order")
    return training.inputs(root / REC, SOURCE)


def predict(h, y, base):
    predictions = []
    for tool in range(8):
        keep = np.arange(8) != tool
        weights = fit(h[:, keep], y[keep])
        past, current = np.split(h[SITES.index(25), tool], 2)
        late = h[SITES.index(31), tool, 8:]
        e = np.where(y[tool, :8], 1, -1)
        s = propose(past, current, e, weights)
        arms = scalar(current, late, e, s, weights)
        arms.update(
            {
                f"read{j}": direct(h[i, tool, 8:], weights["read"][i]) > 0
                for i, j in enumerate(SITES)
            }
        )
        arms["base"] = base[tool, 8:] > 0
        predictions.append(
            {
                **s,
                **{"arm_" + k: v for k, v in arms.items()},
                **{"fit_" + k: v for k, v in weights.items()},
            }
        )
    return training.stack(predictions)


def create(folder):
    rows = calls.load(folder / "history.json", HISTORY, False)
    h, base, y, _ = prior(folder.parent)
    for name, arrays in (("questions", inputs(rows)), ("heads", fit(h, y))):
        p = folder / (name + ".npz")
        with p.open("xb") as f:
            np.savez_compressed(f, **arrays)
        print(p.name, io.sha(p))
    io.save(
        folder / "training.json",
        {
            "registration": calls.REG,
            "prior": SOURCE,
            "trainingOnly": True,
            "sites": list(SITES),
        },
        predict(h, y, base),
    )


if __name__ == "__main__":
    create(Path(sys.argv[1]))
