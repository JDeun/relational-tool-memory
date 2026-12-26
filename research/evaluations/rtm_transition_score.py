"""R985. Evaluate signed transition forecasts and causal state calibration."""

import numpy as np
import rtm_aligned_score as aligned
import rtm_transition_learning as model
import torch

DIGEST = "bd564c7679683e273687fda3fd5a9263f9e767e2714815f41e6baa9a7fbb18aa"


def verify():
    data = model.b.fresh.read(model.PATH)
    assert model.trial.digest(data) == DIGEST
    pi, _ = model.train(np.array(data["trainLogs"]))
    np.testing.assert_allclose(pi, data["weights"], atol=1e-12, rtol=0)
    preds = {
        k: np.array(v).reshape(3, 128, 64, 3, 2) for k, v in data["predictions"].items()
    }
    for p in preds.values():
        assert np.isfinite(p).all() and p.min() >= 0
        np.testing.assert_allclose(p.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    return preds


def report():
    mass = verify()
    direct = aligned.direct
    _, controls = aligned.verify()
    _, x, t, y, phase, novel = direct.load()
    np.testing.assert_allclose(mass["independent"], x, rtol=0, atol=1e-10)
    base = controls["removed"]
    target = {k: v[..., 1].sum(-1) for k, v in mass.items()}
    label = np.eye(3)[np.where(phase > 2, 0, phase)]
    state = {k: np.square(v.sum(-1) - label).sum(-1) for k, v in mass.items()}
    results = {}
    for name, p in target.items():
        extra = {k: ((v - y) ** 2).mean((1, 2)) for k, v in controls.items()}
        if name != "uniform":
            extra["uniform"] = ((target["uniform"] - y) ** 2).mean((1, 2))
        row = direct.compare(p, base, y, t, phase, novel, extra)
        row["causeBrier"] = state[name].mean((1, 2)).tolist()
        row["causeGain"] = (state["independent"] - state[name]).mean((1, 2)).tolist()
        row["causePhases"] = direct.phases.gain_groups(
            state[name], state["independent"], t, direct.phases.phase_masks(phase)
        )
        results[name] = row
    return {
        "run": 985,
        "inputs": DIGEST,
        "controls": aligned.PRED,
        "heldTargets": y.size,
        "newTargets": 0,
        "results": results,
        "pass": results["learned"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.b.decoder.print_report(report())
