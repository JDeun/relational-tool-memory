"""R1971. Score probable recovery against earlier projection and matched alternatives."""

import json
import sys

import numpy as np
import rtm_carry_probe_recovery as trial
import torch

prev = trial.origin.prev


def assess(m, f, y, groups, weights, previous):
    name = m + "_cause"
    primary = "gate_" + name
    refs = ["keep", "gate_linear_cause", "gate_bilinear_cause"]
    labels = [
        *previous["margins"],
        name,
        "gate_" + m + "_both",
        "gate_" + m + "_outcome",
        "gate_" + m + "_reverse",
        "age_" + m,
        "changeEnded_" + m,
        "gate_linear_cause",
        "gate_bilinear_cause",
    ]
    assert len(set(labels)) == len(labels) == 27 and primary not in labels
    error = (f[primary] - y) ** 2
    mask = groups["later"]
    n = mask.sum((1, 2))
    panels = {}
    paired = {}
    for other in labels:
        d = (f[other] - y) ** 2 - error
        panels[other] = ((mask * d).sum((1, 2)) / n).tolist()
        if other in refs or other in (name, "faultEnded"):
            paired[other] = {
                k: prev.paired.estimate(d, weights, v) for k, v in groups.items()
            }
    for sub in previous["paired"]["keep"]:
        before = previous["paired"]["keep"][sub]["mean"]
        assert (
            abs(paired["keep"][sub]["mean"] - paired[name][sub]["mean"] - before)
            < 1e-12
        )
    # For binary y, a segment's best prediction is necessarily an endpoint.
    assert np.isin(y, [0, 1]).all()
    ideal = np.maximum(0, (f["keep"] - y) ** 2 - (f[name] - y) ** 2)
    upper = (mask * ideal).sum((1, 2)) / n
    assert np.all(upper + 1e-12 >= panels["keep"])
    gates = {
        "margin": min(min(v) for v in panels.values()) >= 0.0005,
        "paired": all(paired[k]["later"]["bounds"][0] > 0 for k in refs),
        "protected": all(
            paired["keep"][k]["mean"] >= 0
            for k in ("change", "fault", "ruleReturn", "faultReturn", "novel")
        ),
    }
    return {
        "brier": float(error[mask].mean()),
        "panels": panels,
        "paired": paired,
        "upperVsKeep": upper.tolist(),
        "gates": gates,
        "pass": all(gates.values()),
    }


def report(lock):
    assert trial.sha(trial.PATH) == lock
    doc, f = trial.prepare()
    trial.verify(doc)
    f.update(zip(doc["names"].tolist(), doc["p"], strict=True))
    path = trial.PATH.with_name("rtm-autoresearch-1871-projection.json")
    assert trial.sha(path) == trial.origin.SCORE
    raw = json.loads(path.read_text())["models"]
    _, _, matched, y, phase, novel = prev.direct.load()
    lag = doc["lag"]
    later = lag > 0
    recovery, part = trial.origin.partition(lag, phase, matched)
    old = part["fault"]
    assert old.sum() == 461 and recovery.sum() == 1280 and later.sum() == 15746
    groups = {
        "later": later,
        "novel": later & novel[..., None],
        "unmatched": later & ~matched[..., None],
        "duringFault": old,
        "otherRecovery": recovery & ~old,
    }
    for i, k in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        groups[k] = later & matched[..., None] & (phase == i)
    np.testing.assert_array_equal(groups["faultReturn"], recovery)
    rates = {k: float(doc["rate"][v].mean()) for k, v in groups.items()}
    weights = prev.paired.draws()
    rows = {m: assess(m, f, y, groups, weights, raw[m]) for m in trial.MODELS}
    prediction = rates["duringFault"] > rates["otherRecovery"] and all(
        rows[m]["paired"][m + "_cause"]["fault"]["mean"] > 0
        and rows[m]["paired"]["keep"]["faultReturn"]["mean"]
        < 0.5 * raw[m]["paired"]["keep"]["faultReturn"]["mean"]
        for m in ("olmo-1b", "qwen-2b")
    )
    return {
        "run": 1971,
        "source": lock,
        "reference": trial.origin.SCORE,
        "development": True,
        "newTargets": 0,
        "rate": rates,
        "models": rows,
        "pass": all(v["pass"] for v in rows.values()),
        "predictionMet": prediction,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
