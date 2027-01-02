"""R857. Separate entry and exit errors from the value of updating trust."""

import json

import numpy as np
import rtm_pair_temporal as temporal
import torch


def audit(x, truth, y):
    r, off, on, _ = np.moveaxis(x, -1, 0)
    initial = r[:, :, :1]
    previous = r[:, :, :-1]
    now = r[:, :, 1:]
    changed = (now > 0.5) != (previous > 0.5)
    toward = (now > 0.5) == truth
    count = changed.sum(-1)
    groups = {"stable": count == 0, "once": count == 1, "returned": count >= 2}

    def loss(weight):
        return (off[:, :, 1:] + weight * (on[:, :, 1:] - off[:, :, 1:]) - y[:, :, 1:]) ** 2

    losses = {
        k: loss(w) for k, w in (("initial", initial), ("current", now), ("previous", previous), ("verified", truth))
    }
    update = losses["previous"] - losses["current"]
    verified = losses["current"] - losses["verified"]

    def mean(arr):
        return float(arr.mean()) if arr.size else None

    rows = {}
    for k, m in groups.items():
        rows[k] = {
            "environments": int(m.sum()),
            "brier": {name: mean(v[m]) for name, v in losses.items()},
            "verificationContribution": float(verified[m].sum() / verified.size),
        }
    transitions = {}
    for event, mask in (("withdraw", now <= 0.5), ("activate", now > 0.5)):
        cases = changed & mask
        repeated = cases & (np.cumsum(changed, axis=-1) >= 2)
        transitions[event] = {}
        for label, subset in (
            ("all", cases),
            ("repeat", repeated),
            ("correct", cases & toward),
            ("incorrect", cases & ~toward),
        ):
            transitions[event][label] = {
                "n": int(subset.sum()),
                "toward": int((subset & toward).sum()),
                "gainVsPrevious": mean(update[subset]),
            }
    assert sum(g["environments"] for g in rows.values()) == count.size
    assert sum(t["all"]["n"] for t in transitions.values()) == int(count.sum())
    assert abs(sum(g["verificationContribution"] for g in rows.values()) - verified.mean()) < 1e-12
    return {
        "brier": {k: mean(v) for k, v in losses.items()},
        "transitions": transitions,
        "groups": rows,
        "recoveryPriority": rows["returned"]["verificationContribution"] >= 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    x, truth, y, _ = temporal.inputs()
    report = audit(x[4:], truth[4:], y)
    ref = json.loads((temporal.ROOT / "rtm-autoresearch-856-temporal.json").read_bytes())
    assert abs(report["brier"]["current"] - ref["targetBrier"]["base"]) < 1e-12
    temporal.b.decoder.print_report({"run": 857, "newTargets": 0, "heldTargets": 896, **report})
