"""R1778. Evaluate normalized interventions against the same policy and prior reads."""

import json
import sys

import numpy as np
import rtm_trust_cause_consecutive_score as previous
import rtm_trust_cause_norm_fit as trial
import torch

fit, reader, old = trial.fit, trial.reader, trial.old
REF = "1eae3ff460a5881b2756944b05bdb973c91296db24c306537fa7e0d0281cf73e"


def sizes(prior, current, off, eligible, weights, mass):
    def size(p):
        z = p - off
        return abs(z[0, ..., None] + weights * (z[1] - z[0])[..., None]) @ mass

    old_size = size(prior)
    new_size = size(current)

    def compare(mask):
        change = (new_size - old_size)[mask]
        return {
            "n": int(mask.sum()),
            "larger": int((change > 1e-12).sum()),
            "smaller": int((change < -1e-12).sum()),
            "previousMedian": float(np.median(old_size[mask])),
            "newMedian": float(np.median(new_size[mask])),
            "previousMean": float(old_size[mask].mean()),
            "newMean": float(new_size[mask].mean()),
        }

    return {"all": compare(np.ones_like(eligible, bool)), "eligible": compare(eligible)}


def report(lock):
    path = reader.root / "rtm-autoresearch-1775-consecutive.json"
    assert reader.sha(path) == REF and reader.sha(trial.PATH) == lock
    assert reader.sha(old.PATH) == trial.study.LOCK
    prior = json.loads(path.read_bytes())
    assert prior["source"] == trial.study.LOCK
    _, held = reader.inputs()
    before = held[1] < 1
    with (
        np.load(trial.PATH, allow_pickle=False) as f,
        np.load(old.PATH, allow_pickle=False) as g,
    ):
        assert (
            str(f["previous"]) == trial.study.LOCK and float(f["floor"]) == trial.FLOOR
        )
        assert str(f["contrasts"]) == old.LOCK
        for k in (
            "names",
            "training",
            "held",
            "contrasts",
            "policy",
            "heldMask",
            "trainMask",
            "ids",
            "order",
            "ordinary",
        ):
            np.testing.assert_array_equal(f[k], g[k])
        baseline, policy = g["prob"], g["heldMask"]
        p = f["prob"]
        v = p[:, :, before]
        np.testing.assert_allclose(
            v, np.broadcast_to(held[3][:2, before], v.shape), atol=1e-10, rtol=0
        )
        gradients = [
            float(v["firstGrad"][fit.net.KINDS.index("internal")]) for v in (g, f)
        ]
    weights = fit.coefficients(held[1], held[2], policy)
    sizes_held = sizes(baseline[0], p[0], held[3][:2], ~before, weights, fit.early.MASS)
    contract = (trial.inputs, fit.early.seal.hist.TRAIN, old.data.HELD)
    result = previous.limit.audit.report(
        lock, trial.PATH, previous=(baseline, policy), input_contract=contract
    )
    for name, panel in result["panels"].items():
        ref = prior["panels"][name]
        for key in ("internal", "direct"):
            k = "previous" if key == "internal" else "previous_direct"
            assert abs(panel["brier"][k] - ref["brier"][key]) < 1e-12
        now = panel["brier"]["internal"]
        difference = ref["brier"]["internal"] - now
        panel["vs1775"] = {k: v - now for k, v in ref["brier"].items()}
        for family in ("vs1771", "vs1766", "vs1769"):
            panel[family] = {k: v + difference for k, v in ref[family].items()}
        panel["pass"] = panel["pass"] and all(
            min(panel[k].values()) >= 0.0005
            for k in ("vs1775", "vs1771", "vs1766", "vs1769")
        )
    return result | {
        "run": 1778,
        "prior": REF,
        "previous": trial.study.LOCK,
        "floor": trial.FLOOR,
        "firstGrad": gradients,
        "magnitudes": sizes_held,
        "beforeSecond": int(before.sum()),
        "pass": all(v["pass"] for v in result["panels"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
