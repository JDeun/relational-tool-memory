"""R1769. Paired grading against all previous fixed and fault-constrained arms."""

import json
import sys

import numpy as np
import rtm_trust_cause_phase_balance as balanced
import rtm_trust_cause_sensitivity_limit as limit
import torch

fit, reader = balanced.fit, balanced.fit.reader
FAULT = "b158c8a6d7c13fca9064d118978c8d09119364334821a0a44a690fa984bc1c64"


def report(lock):
    assert reader.sha(balanced.PATH) == lock and reader.sha(fit.PATH) == limit.LOCK
    path = reader.root / "rtm-autoresearch-1766-fault.json"
    assert reader.sha(path) == FAULT
    prior = json.loads(path.read_bytes())
    teacher = balanced.paired.teacher()
    phase = teacher["phase"].ravel()
    weight = balanced.weights(phase)
    with (
        np.load(balanced.PATH, allow_pickle=False) as f,
        np.load(fit.PATH, allow_pickle=False) as old,
    ):
        np.testing.assert_array_equal(f["teacher"], teacher["teacher"])
        np.testing.assert_array_equal(f["importance"], weight.numpy())
        np.testing.assert_array_equal(f["phase"], phase)
        for k in (
            "names",
            "order",
            "ids",
            "heldMask",
            "trainMask",
            "training",
            "policy",
            "held",
        ):
            np.testing.assert_array_equal(f[k], old[k])
        previous = old["prob"], old["heldMask"]
    result = limit.audit.report(lock, balanced.PATH, weight, previous)
    for name, panel in result["panels"].items():
        controls = prior["panels"][name]["brier"]
        assert len(controls) == 32
        now = panel["brier"]
        for k in ("internal", "direct"):
            arm = "previous" if k == "internal" else "previous_direct"
            assert abs(now[arm] - controls["free_" + k]) < 1e-12
        panel["vs1766"] = {k: v - now["internal"] for k, v in controls.items()}
        panel["pass"] = panel["pass"] and min(panel["vs1766"].values()) >= 0.0005
    return result | {
        "run": 1769,
        "teacher": str(teacher["teacher"]),
        "phaseCounts": np.bincount(phase).tolist(),
        "trainingMass": (
            np.bincount(phase, weights=weight.numpy()) / len(phase)
        ).tolist(),
        "previous": limit.LOCK,
        "controls": FAULT,
        "pass": all(p["pass"] for p in result["panels"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
