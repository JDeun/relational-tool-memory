"""R1247. Family agreement and transfer to excluded blocks."""

import numpy as np
import rtm_trust_agreement as study
import rtm_trust_prevalence_score as previous
import torch

task = previous.task

LOCK = "873ef4d9dd8ca3533a9619996b3bd2dc9e044a0f075f57f9ce0210738cc6b0d2"
b, baseline = task.b, task.baseline


def report():
    doc = b.fresh.read(study.PATH)
    assert task.trial.digest(doc) == LOCK and doc == study.prepare()
    shares = b.fresh.read(task.PATH)
    assert task.trial.digest(shares) == previous.LOCK
    direct = baseline.read(None, baseline.DIRECT)
    _, _, _, y, phase, controls, stats, _ = baseline.previous.inputs()
    values = {}
    for k, v in (direct["forecasts"] | shares["forecasts"] | doc["forecasts"]).items():
        loss, metrics = baseline.score.metrics_for(np.array(v["joint"]), y, phase)
        assert k not in controls
        controls[k] = loss
        values[k] = metrics
    compare = baseline.earlier.prev.study.compare
    rows = {}
    for k in doc["forecasts"]:
        refs = {
            j: compare(cost - controls[k], True)
            for j, cost in controls.items()
            if j != k
        }
        diag = {j: stats[j] - values[k][j] for j in ("cause", "fault", "returned")}
        rows[k] = {
            "changed": doc["forecasts"][k]["changed"],
            "scores": values[k],
            "vs": refs,
            "vsZero": diag,
            "best": min(refs, key=lambda j: refs[j]["gain"]),
            "pass": all(v["pass"] for v in refs.values()) and min(diag.values()) >= 0,
        }
    return {
        "run": 1247,
        "folds": [[m["included"], m["excluded"]] for m in doc["meta"].values()],
        "source": LOCK,
        "pairs": 64,
        "newTargets": 0,
        "primary": "agree",
        "results": rows,
        "pass": rows["agree"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
