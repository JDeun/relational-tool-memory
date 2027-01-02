"""R1775. Grade consecutive interventions under the frozen three-query policy."""

import json
import sys

import numpy as np
import rtm_trust_cause_consecutive_fit as trial
import rtm_trust_cause_sensitivity_limit as limit
import torch

reader, fit = trial.reader, trial.fit
REF = "80fccb16fd7abba8c5cb0bb4ec9231ec1c286dcac2eb821d39039fee529ff3a5"


def report(lock):
    path = reader.root / "rtm-autoresearch-1771-agreement.json"
    assert reader.sha(path) == REF and reader.sha(trial.PATH) == lock
    prior = json.loads(path.read_bytes())
    assert reader.sha(fit.PATH) == limit.LOCK
    _, held = reader.inputs()
    before = held[1] < 1
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(fit.PATH, allow_pickle=False) as g,
    ):
        assert str(f["contrasts"]) == trial.LOCK
        for k in ("names", "policy", "heldMask", "trainMask", "ids", "order"):
            np.testing.assert_array_equal(f[k], g[k])
        p = f["prob"][:, :, before]
        np.testing.assert_allclose(
            p, np.broadcast_to(held[3][:2, before], p.shape), atol=1e-10, rtol=0
        )
        previous = g["prob"], g["heldMask"]
    contract = (trial.inputs, fit.early.seal.hist.TRAIN, trial.data.HELD)
    result = limit.audit.report(
        lock, trial.PATH, previous=previous, input_contract=contract
    )
    for name, panel in result["panels"].items():
        old = prior["panels"][name]
        assert len(old["brier"]) == 42
        assert abs(old["brier"]["old"] - panel["brier"]["previous"]) < 1e-12
        now = panel["brier"]["internal"]
        difference = old["brier"]["internal"] - now
        panel["vs1771"] = {k: v - now for k, v in old["brier"].items()}
        for family in ("vs1766", "vs1769"):
            panel[family] = {k: v + difference for k, v in old[family].items()}
        panel["pass"] = panel["pass"] and all(
            min(panel[k].values()) >= 0.0005 for k in ("vs1771", "vs1766", "vs1769")
        )
    return result | {
        "run": 1775,
        "prior": REF,
        "beforeSecond": int(before.sum()),
        "previous": limit.LOCK,
        "contrasts": trial.LOCK,
        "pass": all(v["pass"] for v in result["panels"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
