"""R1053. Distinguish the value of timing a switch from knowing which rule applies."""

import json

import numpy as np
import rtm_age_limit as limit
import torch

b, root = limit.b, limit.root
e = limit.evidence
GROUPS = {
    "begun": [0, 1, 1, 1],
    "active": [0, 1, 1, 0],
    "rule": [0, 1, 0, 0],
    "all": [0, 1, 2, 3],
}


def conditional(z, state, partition):
    assignment = np.eye(max(partition) + 1)[partition]
    mass = z.sum(-1) @ assignment
    joint = z[..., 1] @ assignment
    values = np.divide(joint, mass, out=np.zeros_like(joint), where=mass > 0)
    base = z[..., 1].sum(-1)
    np.testing.assert_allclose((values * mass).sum(-1), base, atol=1e-12, rtol=0)
    var = (mass * (values - base[..., None]) ** 2).sum(-1)
    np.testing.assert_allclose(
        base * (1 - base) - (mass * values * (1 - values)).sum(-1),
        var,
        rtol=0,
        atol=1e-12,
    )
    index = np.asarray(partition)[state][..., None]
    chosen = np.take_along_axis(mass, index, axis=-1)[..., 0]
    assert chosen.min() > 0
    return np.take_along_axis(values, index, axis=-1)[..., 0], var, float(chosen.min())


def diagnose(z, y, phase, low, ref):
    assert y.shape == phase.shape == low.shape == z.shape[:-2]
    assert set(np.unique(phase)) == set(range(5))
    high = z[..., 1].sum(-1)
    base = (y - high) ** 2
    den, delta = (high - low) ** 2, (high - low) * (y - low)
    weights = []
    for i in range(5):
        mask = phase == i
        a = den[mask].sum()
        u = delta[mask].sum()
        w = np.clip(u / a, 0, 1) if a else 0.0
        assert min((a * w - u) * (1 - w), (a * w - u) * (-w)) >= -1e-12
        weights.append(float(w))
    state = np.minimum(phase, 3).astype(int)
    best = ref["bestBrier"]

    def results(p):
        gain = base - (y - p) ** 2
        return {
            "vsBoth": float(gain.mean()),
            "vsBest": float(best - ((y - p) ** 2).mean()),
            "phaseGain": [float(gain[phase == i].mean()) for i in range(5)],
        }

    mix = {"five": results(low + np.asarray(weights)[phase.astype(int)] * (high - low))}
    info = {}
    for name, partition in GROUPS.items():
        p, var, minimum = conditional(z, state, partition)
        info[name] = results(p) | {"expected": float(var.mean()), "minMass": minimum}
        if name != "all":
            mix[name] = results(np.where(np.asarray(partition)[state], high, low))
            assert mix[name]["vsBest"] <= mix["five"]["vsBest"] + 1e-12
    assert info["all"]["expected"] + 1e-12 >= max(v["expected"] for v in info.values())
    return {
        "phaseCounts": np.bincount(phase.astype(int).ravel()).tolist(),
        "bothBrier": float(base.mean()),
        "weights": weights,
        "mix": mix,
        "conditioned": info,
        "below": mix["five"]["vsBest"] + 1e-12 < 0.0005,
        "intervalGap": ref["policies"]["interval"]["gainUpper"] - mix["five"]["vsBest"],
        "ruleAboveActive": info["rule"]["vsBoth"] > info["active"]["vsBoth"],
    }


def report():
    ref = json.loads((root / "rtm-autoresearch-1052-alert-limit.json").read_bytes())
    assert ref["source"] == limit.SOURCE
    orig = json.loads((root / "rtm-autoresearch-1043-evidence.json").read_bytes())
    _, preds = e.freq.read()
    controls = e.score.controls()
    panels = {}
    for name, z in e.score.frozen().items():
        _, y, phase = controls[name]
        low = preds[name]["low_learned"]
        v = diagnose(z[..., 3, :, :, :], y, phase, low, ref["panels"][name])
        assert abs(v["bothBrier"] - orig[name]["brier"]["age_both"]) < 1e-12
        panels[name] = v
    return {
        "run": 1053,
        "source": e.score.SOURCE,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
