"""R1616. A label-aware upper limit on improvement for each allowed support."""

import json

import numpy as np
import rtm_carry_envelope as study
import torch

LOCK = "f3087bda680a600e3c8b6a8cdefd454d387537b8fe655d976d3689e048a38e0e"
OLD = "69aecb83be6390b035fa4bd34f507f7c93bf75efc663e080071223a5f0b6d393"
b, direct = study.b, study.previous.direct


def reference():
    path = study.PATH.with_name("rtm-autoresearch-1614-entry.json")
    assert b.decoder.sha256_file(path) == OLD
    return json.loads(path.read_bytes())["models"]


def controls(row):
    panels = [row["panels"][k] for k in direct.phases.IDS]
    keys = set(panels[0]["margins"]) - {"best908"}
    assert len(keys) == 258
    return {
        k: np.array([p["brier"] + p["margins"][k] for p in panels])
        for k in sorted(keys)
    } | {"entry_reversed": np.array([p["brier"] for p in panels])}


def report():
    assert b.decoder.sha256_file(study.PATH) == LOCK
    with np.load(study.PATH, allow_pickle=False) as doc:
        assert (
            tuple(doc["models"]) == study.split.MODELS
            and tuple(doc["modes"]) == study.MODES
        )
        assert str(doc["parent"]) == study.previous.LOCK
        bounds = doc["bounds"]
    old = reference()
    _, _, _, y, _, _ = direct.load()
    assert np.isin(y, [0, 1]).all() and bounds.shape == (3, 3, *y.shape, 2)
    rows = {}
    for m, limits in zip(study.split.MODELS, bounds, strict=True):
        panels = old[m]["panels"]
        best = np.array(
            [
                panels[k]["brier"] + min(0, min(panels[k]["margins"].values()))
                for k in direct.phases.IDS
            ]
        )
        best = np.minimum(best, np.stack(list(controls(old[m]).values())).min(0))
        chosen = np.clip(y, limits[..., 0], limits[..., 1])
        floor = ((chosen - y) ** 2).mean((-2, -1))
        assert np.all(np.diff(floor, axis=0) <= 1e-12)
        gains = best - floor + 1e-12
        rows[m] = {
            k: {
                "best": best.tolist(),
                "floor": floor[i].tolist(),
                "upper": gains[i].tolist(),
                "excluded": int((gains[i] < 0.0005).sum()),
            }
            for i, k in enumerate(study.MODES)
        }
    return {
        "run": 1616,
        "source": LOCK,
        "previous": OLD,
        "models": rows,
        "heldTargets": y.size,
        "newTargets": 0,
        "predictionMet": all(r["entry"]["excluded"] == 3 for r in rows.values())
        and any(r["all"]["excluded"] == 0 for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
