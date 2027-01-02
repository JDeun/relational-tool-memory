"""R916. Choose response reliability using earlier contradictions and pre-response odds."""

import json

import numpy as np
import rtm_cause_reliability_score as score
import torch

ROOT, b, trial = score.ROOT, score.b, score.trial


def cues(step, initial, reply, q):
    recent = np.zeros_like(step, dtype=bool)
    for i in range(1, step.shape[-1]):
        age = step[..., i : i + 1] - step[..., :i]
        recent[..., i] = (
            (age > 0) & (age <= 16) & (initial[..., :i] != reply[..., :i])
        ).any(-1)
    unexpected = np.where(initial == 1, q[..., 0], q[..., 1]) >= 0.1
    return {"recent": recent, "predicted": unexpected, "either": recent | unexpected}


def report():
    source = b.fresh.read(ROOT / "rtm-autoresearch-913-inputs.json.gz")
    key = trial.digest(source)
    assert (
        key
        == json.loads((ROOT / "rtm-autoresearch-913-recheck.json").read_bytes())[
            "inputDigest"
        ]
    )
    _, t, y, phase, novel, ref = score.experiment.checks.geometry.inputs()
    assert source["inputs"] == ref["inputs"]
    arr = np.array([r["rows"] for r in source["sets"]]).reshape(3, 128, 8, 9)
    step, forecast = score.local(arr)
    labels, states = [np.take_along_axis(v, step, -1) for v in (y, phase)]
    initial, reply, q = arr[..., 1], arr[..., 2], arr[..., 5:7]
    masks = cues(step, initial, reply, q)
    for i in range(8):
        changed = reply.copy()
        changed[..., i:] = 1 - changed[..., i:]
        for k, v in cues(step, initial, changed, q).items():
            np.testing.assert_array_equal(v[..., : i + 1], masks[k][..., : i + 1])
    stats = {}
    for k, v in masks.items():
        loss = (np.where(v, forecast["one"], forecast["five"]) - labels) ** 2
        tests = {}
        for rate in ("one", "five"):
            result = score.compare(
                (forecast[rate] - labels) ** 2, loss, states, t, novel, False
            )
            result["pass"] = (
                result["pass"] and result["groups"]["stableOrBefore"]["all"] >= -0.005
            )
            tests[rate] = result
        stats[k] = {
            "useOne": int(v.sum()),
            "byState": {
                s: float(v[states == i].mean())
                for i, s in enumerate(score.phases.NAMES)
            },
            "tests": tests,
            "pass": all(x["pass"] for x in tests.values()),
        }
    return {
        "run": 916,
        "inputDigest": key,
        "newTargets": 0,
        "checks": step.size,
        "results": stats,
        "pass": stats["either"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
