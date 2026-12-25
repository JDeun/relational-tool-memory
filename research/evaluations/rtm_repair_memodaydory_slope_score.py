"""Post-seal audit and scoring of the held-out, full-context slope comparison."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_slope_check as check
import rtm_repair_memodaydory_slope_controls as controls
import rtm_repair_memodaydory_slope_eval as run
import rtm_repair_memodaydory_slope_metrics as metrics
from rtm_repair_memodaydory_overlap import compare
from rtm_repair_memodaydory_recall_score import observations
from rtm_repair_memodaydory_swap import evaluate as paired


def diagnostics(raw, yes, layout):
    bits = raw["bits"].reshape(11, 8, 4, 2)
    scores = raw["final"].astype(float)
    active = raw["amplitude"][2] != 0
    delta = scores - scores[0]
    if delta[[2, 7]][:, ~active].any():
        raise ValueError("Nonzero effect without writing")
    gaps = {}
    for j in (3, 4, 5, 6):
        e = (delta[2] - delta[j])[active]
        gaps[str(j)] = {
            "mae": float(abs(e).mean()) if e.size else None,
            "rmse": float(np.sqrt((e**2).mean())) if e.size else None,
            "max": float(abs(e).max(initial=0)),
            "decisionsDiffer": int((bits[j] != bits[2]).sum()),
        }
    inactive = ~active
    y = yes.reshape(8, 8)
    loss = np.logaddexp(0, np.where(y, -scores, scores))
    full = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    # Early predictions do not have a final margin. Only pass their signs
    # to paired routines, leaving the genuine baseline margins unchanged.
    early = raw["strong"] | raw["sent"]
    scores[early] = np.where(raw["bits"][early], 1, -1)
    scores = scores.reshape(bits.shape)
    pair = paired(scores, yes, layout)
    relative = compare(scores, yes, layout, 2)
    if pair["hits"] != relative["hits"] or not np.array_equal(
        pair["hits"], (bits == yes).sum((1, 2, 3))
    ):
        raise ValueError("Paired score mismatch")
    return {
        "active": int(active.sum()),
        "held": int(inactive.sum()),
        "activeHits": (raw["bits"][:, active] == y[active]).sum(1).tolist(),
        "heldHits": (raw["bits"][:, inactive] == y[inactive]).sum(1).tolist(),
        "meanLogLoss": {str(j): float(loss[j].mean()) for j in full},
        "directResidual": gaps,
        "maxEvenShift": float(abs((delta[2] + delta[7]) / 2).max()),
        "maxOddShift": float(abs((delta[2] - delta[7]) / 2).max()),
        "paired": pair,
        "relative": relative,
    }


def report(stage, folder, readout, seal):
    meta = folder / "devrun.json"
    raw = io.load(meta, seal)
    info = json.loads(meta.read_text())
    if (
        not info.pop("torch", None)
        or info.pop("raw", None) != io.sha(folder / "devrun.npz")
        or info != run.expected()
        or io.sha(readout) != run.bridge.WEIGHT
        or io.sha(folder / "dev.npz") != run.train.DEV
        or io.sha(folder / "params.npz") != run.PARAMS
        or run.DIRECT != metrics.DIRECT
        or run.SEED != 984202
        or run.REPEATS != 3
        or any(raw[k].shape != (11, 8, *s) for k, s in run.CAPTURES.items())
    ):
        raise ValueError("Protocol mismatch")
    run.bridge.same(raw["order"], run.schedule(), "schedule")
    from rtm_repair_memodaydory_slope_prepare import SEEDS, design, targets

    layout = design(SEEDS[1])[1]
    with np.load(readout, allow_pickle=False) as f:
        relation, theta = f["relation"], f["orientation"]
    with np.load(folder / "params.npz", allow_pickle=False) as f:
        params = dict(f)
    with np.load(folder / "dev.npz", allow_pickle=False) as f:
        records = f["text"].tolist()
    lengths = observations(raw, records, layout)
    audit = {
        "seal": seal,
        **lengths,
        "writes": check.verify(raw, relation, theta, params),
        "controls": controls.verify(raw, relation, theta, records),
    }
    if stage == "verify":
        return audit
    if audit != json.loads((folder / "checks.json").read_text()):
        raise ValueError("Verify controls before scoring")
    yes, conflict, english = targets(SEEDS[1])
    if (
        (raw["near"] & conflict).any()
        or (raw["boundary"] & ~conflict).any()
        or not np.array_equal(english, layout % 2 == 0)
    ):
        raise ValueError("Invalid held-out schedule")
    result = metrics.evaluate({**raw, "layout": layout}, yes.reshape(8, 8))
    if stage == "score":
        return {"seal": seal, **result}
    if stage != "detail" or {"seal": seal, **result} != json.loads(
        (folder / "scores.json").read_text()
    ):
        raise ValueError("Verify scores before diagnostics")
    return {"seal": seal, **diagnostics(raw, yes, layout)}


if __name__ == "__main__":
    stage, folder, readout, seal = sys.argv[1:]
    print(
        json.dumps(
            report(stage, Path(folder), Path(readout), seal),
            sort_keys=True,
            allow_nan=False,
        )
    )
