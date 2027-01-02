"""R1593. Diagnose the value of knowing the current state versus its cause."""

import json

import numpy as np
import rtm_carry_conditional as study
import rtm_carry_oracle_score as prior
import torch

LOCK = "c3f9f9d2241c817a8463716efbab8dc51e0bd36e378f3f7d71c875907a380352"
PARENT = "95284c567535ffebac2a8ab99be1eaed84cbb86905f8cf19c7298e3f7637a63a"
b, root, direct = study.b, study.root, prior.direct


def report():
    path = root / "rtm-autoresearch-1590-cause.json"
    assert b.decoder.sha256_file(path) == PARENT
    ref = json.loads(path.read_bytes())
    doc = b.fresh.read(study.PATH)
    before = b.fresh.read(prior.study.PATH)
    assert (
        study.onset.timing.digest(doc) == LOCK
        and study.onset.timing.digest(before) == prior.LOCK
    )
    base, normal, change, fault, either = np.moveaxis(
        np.asarray(doc["predictions"]), -1, 0
    )
    zero, c, f = np.moveaxis(np.asarray(before["predictions"]), -1, 0)
    np.testing.assert_allclose(zero, base, atol=1e-12, rtol=0)
    _, _, _, y, phase, _ = direct.load()
    assert direct.phases.NAMES[1:3] == ("changedRule", "inspectionFault")
    active = (phase == 1) | (phase == 2)
    state = np.where(active, phase, 0)
    mass = np.asarray(doc["mass"])
    unsupported = (
        np.take_along_axis(mass, state[..., None].astype(int), axis=-1)[..., 0] == 0
    )
    previous = np.where(phase == 1, c, np.where(phase == 2, f, zero))
    old_gain = (base - y) ** 2 - (previous - y) ** 2
    truth = np.where(phase == 1, change, fault)
    policies = {
        "activity": np.where(active, either, base),
        "cause": np.where(active, truth, base),
        "always": np.where(active, truth, normal),
        "reversed": np.where(active, np.where(phase == 1, fault, change), base),
    }
    masks = {k: phase == i for i, k in enumerate(direct.phases.NAMES)}
    weights = prior.paired.draws()
    all_rows = np.ones_like(y, dtype=bool)
    rows = {}
    for name, p in policies.items():
        delta = (base - y) ** 2 - (p - y) ** 2
        gain = prior.paired.estimate(delta, weights, all_rows)
        contribution = {k: float((mask * delta).mean()) for k, mask in masks.items()}
        assert abs(sum(contribution.values()) - gain["mean"]) < 1e-12
        panels = {}
        for i, k in enumerate(direct.phases.IDS):
            compare = ref["results"]["correct"]["panels"][k]
            assert abs(old_gain[i].mean() - compare["vsRemoved"]) <= 1e-12
            change_in_gain = float((delta[i] - old_gain[i]).mean())
            best = min(compare["vsBest"].values()) + change_in_gain
            panels[k] = {
                "vsBest": best,
                "vsRemoved": float(delta[i].mean()),
                "vs1590": change_in_gain,
                "passMean": best >= 0.0005,
                "unsupportedTrue": int(unsupported[i].sum()),
            }
        rows[name] = {
            "panels": panels,
            "gain": gain,
            "contribution": contribution,
            "vs1590": prior.paired.estimate(delta - old_gain, weights, all_rows),
            "active": prior.paired.estimate(delta, weights, active),
        }
    return {
        "run": 1593,
        "forecasts": LOCK,
        "parent": PARENT,
        "heldTargets": y.size,
        "newTargets": 0,
        "unsupported": {
            k: int((mask & unsupported).sum()) for k, mask in masks.items()
        },
        "results": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
