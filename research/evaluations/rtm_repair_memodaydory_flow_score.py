"""Post-seal audit and scoring of the held-out layer-42 flow comparison."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_flow_metrics as metrics
import rtm_repair_memodaydory_flow_run as run
import rtm_repair_memodaydory_slope_check as check
import rtm_repair_memodaydory_slope_controls as controls
from rtm_repair_memodaydory_bridge_detail import _cycle
from rtm_repair_memodaydory_flow_detail import diagnostics
from rtm_repair_memodaydory_flow_verify import verify
from rtm_repair_memodaydory_recall_score import observations

ASSIGNMENT = 985174


def restore(raw, relation, theta):
    h = raw["h42"][11].reshape(64, -1)
    delta = raw["delta"][11].reshape(64, -1)
    cycle, pre, post, written = _cycle(h, delta, relation, theta)
    return {
        **cycle,
        "changedRows": int(written.sum()),
        "maxRelationShift": float(abs(post[0] - pre[0]).max()),
        "maxOrientationShift": float(abs(post[1] - pre[1]).max()),
    }


def report(stage, folder, readout, seal):
    params_file = folder.parent / "rtm-dory2-cpu-slope-c295ae6dd" / "params.npz"
    meta = folder / "flow.json"
    raw = io.load(meta, seal)
    info = json.loads(meta.read_text())
    if (
        not info.pop("torch", None)
        or info.pop("raw", None) != io.sha(folder / "flow.npz")
        or info != run.expected()
        or io.sha(readout) != run.bridge.WEIGHT
        or io.sha(folder / "questions.npz") != run.QUESTIONS
        or io.sha(params_file) != run.slope.PARAMS
        or run.DIRECT != metrics.DIRECT
        or run.SEED != 985102
        or run.REPEATS != 3
        or any(
            raw[k].shape != (19, 8, *s) or raw[k].dtype != run.capture_type(k)
            for k, s in run.CAPTURES.items()
        )
    ):
        raise ValueError("Protocol mismatch")
    run.bridge.same(raw["order"], run.schedule(), "schedule")
    from rtm_repair_memodaydory_flow_prepare import select
    from rtm_repair_memodaydory_slope_prepare import design, targets

    layout = design(ASSIGNMENT)[1]
    with np.load(readout, allow_pickle=False) as f:
        relation, theta = f["relation"], f["orientation"]
    with np.load(params_file, allow_pickle=False) as f:
        params = dict(f)
    with np.load(folder / "questions.npz", allow_pickle=False) as f:
        records = f["text"].tolist()
    seed, generated = select()
    if seed != ASSIGNMENT or not np.array_equal(records, generated):
        raise ValueError("Invalid frozen panel assignment")
    legacy = {k: v[:11] if k in run.CAPTURES else v for k, v in raw.items()}
    lengths = observations(raw, records, layout)
    audit = {
        "seal": seal,
        **lengths,
        "flow": verify(raw, relation, theta, params),
        "restoration": restore(raw, relation, theta),
        "writes": check.verify(legacy, relation, theta, params),
        "controls": controls.verify(legacy, relation, theta, records),
    }
    if stage == "verify":
        return audit
    if audit != json.loads((folder / "checks.json").read_text()):
        raise ValueError("Verify controls before scoring")
    yes, conflict, english = targets(ASSIGNMENT)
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
