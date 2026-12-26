"""R1245. Scenario sensitivity at fixed sampling and update budgets."""

import numpy as np
import rtm_trust_prevalence as task
import torch

LOCK = "7da5407d9e61d292ae38bb5614675b8b86e206565a9401db002f61a2e3505b1d"
b, baseline = task.b, task.baseline


def report():
    doc = b.fresh.read(task.PATH)
    assert task.trial.digest(doc) == LOCK and doc == task.prepare()
    direct = baseline.read(None, baseline.DIRECT)
    _, _, _, y, phase, controls, stats, _ = baseline.previous.inputs()
    values = {}
    for k, v in (direct["forecasts"] | doc["forecasts"]).items():
        loss, metrics = baseline.score.metrics_for(np.array(v["joint"]), y, phase)
        assert k not in controls
        controls[k] = loss
        values[k] = metrics
    compare = baseline.earlier.prev.study.compare
    rows = {}
    for name in doc["meta"]:
        k = name if name != "share_50" else "four_bilinear"
        refs = {
            j: compare(cost - controls[k], True)
            for j, cost in controls.items()
            if j != k
        }
        diag = {j: stats[j] - values[k][j] for j in ("cause", "fault", "returned")}
        rows[name] = {
            "training": doc["meta"][name]["trainingByScenario"],
            "scores": values[k],
            "vs": refs,
            "vsZero": diag,
            "best": min(refs, key=lambda j: refs[j]["gain"]),
            "pass": all(v["pass"] for v in refs.values()) and min(diag.values()) >= 0,
        }
    return {
        "run": 1245,
        "source": LOCK,
        "pairs": 64,
        "newTargets": 0,
        "primary": "share_75",
        "results": rows,
        "pass": rows["share_75"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
