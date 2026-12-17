"""R1095. Separate identification of inspection faults from downstream utility."""

import json

import numpy as np
import rtm_age_fault_odds_score as prior
import rtm_age_fault_teacher as teacher
import torch

score, study, b = prior.score, prior.study, prior.b
LOCK = "b90f30bdf3bf4d1c7e7cb0b08a857dd169f283ae1dca5581380411fc9ec05788"


def panel(name, losses, phase, ref, cause):
    key = "teacher_bilinear"
    compare = score.trial.audited.inference.compare
    vs = {}
    for k, v in losses.items():
        if k == key:
            continue
        r = compare(v - losses[key], name == "pairs")
        r["pass"] = bool(
            r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
        )
        vs[k] = r
    fault = {
        n: compare(v - cause[key], name == "pairs")
        for n, v in cause.items()
        if n != key
    }
    for r in fault.values():
        r["pass"] = bool(r["gain"] > 0 and r["bounds"][0] > 0)
    phases = [float((losses[ref] - losses[key])[phase == i].mean()) for i in range(5)]
    return {
        "vs": vs,
        "cause": fault,
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "causeBrier": {k: float(v.mean()) for k, v in cause.items()},
        "phaseVsOff": phases,
        "pass": min(phases[1:]) >= 0
        and fault["off"]["pass"]
        and all(v["pass"] for v in vs.values()),
    }


def report():
    doc = b.fresh.read(teacher.PATH)
    assert study.digest(doc) == LOCK and doc == teacher.prepare()
    old = b.fresh.read(study.PATH)
    assert study.digest(old) == prior.LOCK
    assert all(doc[k] == old[k] for k in ("source", "confirmed", "training", "held"))
    baseline = json.loads(
        (study.root / "rtm-autoresearch-1093-direct.json").read_bytes()
    )
    assert baseline["forecasts"] == prior.LOCK
    raw, confirmed, panels = score.controls()
    result = {}
    for condition, rows, ref in (
        ("original", raw, "reassess"),
        ("confirmed", confirmed, "both"),
    ):
        x = study.encode(rows)
        off = teacher.fault(x, np.zeros(12288))
        task = teacher.fault(x, old["outputs"]["fault_bilinear"][condition]["s"])
        result[condition] = {}
        for name, (all_losses, y, phase, _) in panels.items():
            known = baseline["panels"][condition][name]["brier"]
            losses = {n: all_losses[n] for n in known if n in all_losses}
            losses.update(
                {
                    n: (np.array(row[condition][name]) - y) ** 2
                    for n, row in old["outputs"].items()
                }
            )
            assert known == {n: float(v.mean()) for n, v in losses.items()}
            truth = phase == 2
            cause = {"off": (off[name] - truth) ** 2, "task": (task[name] - truth) ** 2}
            for n, row in doc["outputs"].items():
                losses[n] = (np.asarray(row[condition][name]) - y) ** 2
                cause[n] = (np.asarray(row[condition]["cause"][name]) - truth) ** 2
            result[condition][name] = panel(name, losses, phase, ref, cause)
    return {
        "run": 1095,
        "forecasts": LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": result,
        "pass": all(d["pass"] for group in result.values() for d in group.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
