"""Prepare text and fit on all historical transitions."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_orbit_call as calls
import rtm_repair_memodaydory_recap_study as training
from rtm_repair_memodaydory_shift_fit import _unit, balanced, ridge
from rtm_repair_memodaydory_shift_signal import SITES, features, separate

HISTORY = "0867580c657b0fe17795f2bdfa6949a4fb7f4dfb171925807a38271503c36dbe"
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


def fit(h, y):
    if (
        h.ndim != 4
        or h.shape[:3] != (len(SITES), len(y), 16)
        or y.shape != (len(y), 16)
        or y.dtype != np.bool_
        or h.dtype != np.float32
        or not len(y)
        or not np.isfinite(h).all()
    ):
        raise ValueError("Expected matched training tools in prior/current order")
    w = h.shape[-1]
    read = np.stack(
        [balanced(_unit(x.reshape(-1, w).astype(float)), y.ravel()) for x in h]
    )
    batch = h[SITES.index(16)]
    sign = np.where(y, 1.0, -1.0)
    f = features(
        batch[:, :8].reshape(-1, w), batch[:, 8:].reshape(-1, w), sign[:, :8].ravel()
    )
    truth = sign[:, 8:].ravel()
    mean, diff = separate(f)
    m, d = separate(truth)
    magnitude = abs(d)
    changed = d != 0
    diff = _unit(diff[changed])
    d = d[changed]
    # The two orientations of one setting contrast share a single target magnitude.
    return {
        "read": read,
        "g": ridge(f, truth),
        "ma": ridge(mean, np.column_stack((m, magnitude))),
        "d": ridge(np.concatenate((diff, -diff)), np.r_[d, -d])
        if len(d)
        else np.zeros(f.shape[1]),
    }


def create(folder):
    rows = calls.load(folder / "history.json", HISTORY, False)
    h, _, y, _ = prior(folder.parent)
    for name, arrays in (("questions", inputs(rows)), ("heads", fit(h, y))):
        p = folder / (name + ".npz")
        with p.open("xb") as fp:
            np.savez_compressed(fp, **arrays)
        print(p.name, io.sha(p))


if __name__ == "__main__":
    create(Path(sys.argv[1]))
