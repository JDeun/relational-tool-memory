"""R1661. Estimate excess harm from a sign fault and distinguish repair from reset."""

import json
import sys

import numpy as np
import rtm_trust_reliability_fault as fault
import torch

trial = fault.trial
seal, b = trial.seal, trial.b
score = seal.score


def measure(p, w, y, counts):
    assert p.shape == (6, 64, 64) and y.shape == (64, 64) and w.shape == (4, 64, 64, 3)
    clean, constant, bad, fixed, reset, replay = (p - y) ** 2
    early = slice(0, fault.START)
    during = slice(fault.START, fault.STOP)
    late = slice(fault.STOP, None)
    np.testing.assert_array_equal(bad[:, early], clean[:, early])
    np.testing.assert_array_equal(fixed[:, early], constant[:, early])
    np.testing.assert_array_equal(fixed[:, late], constant[:, late])
    np.testing.assert_array_equal(replay[:, late], clean[:, late])
    np.testing.assert_array_equal(w[3, :, late], w[0, :, late])

    def comp(d, sl):
        ok = np.zeros_like(y, bool)
        ok[:, sl] = True
        return score.compare(d.reshape(4, 2, 8, 64), ok.reshape(4, 2, 8, 64), counts)

    fixed_damage = fixed - constant
    adaptive_damage = bad - clean
    diff = fixed_damage - adaptive_damage
    np.testing.assert_allclose(
        diff, (fixed - bad) - (constant - clean), atol=1e-15, rtol=0
    )
    injury = comp(fixed_damage, during)
    effect = comp(diff, during)
    residual = comp(adaptive_damage, late)
    return {
        "fixedHarm": injury,
        "adaptiveHarm": comp(adaptive_damage, during),
        "mitigation": effect,
        "cleanGain": comp(constant - clean, during),
        "faultGain": comp(fixed - bad, during),
        "residualHarm": residual,
        "resetHarm": comp(reset - clean, late),
        "replayHarm": comp(replay - clean, late),
        "maxPosteriorDrift": float(abs(w[1, :, late] - w[0, :, late]).max()),
        "trustMovement": float((w[1, :, during, 0] - w[0, :, during, 0]).mean()),
        "mitigationSupported": bool(injury["gain"] > 0 and effect["bounds"][0] > 0),
    }


def report(lock):
    assert seal.sha(fault.PATH) == lock and seal.sha(trial.PATH) == fault.LOCK
    items, _, key = seal.load()
    old = json.loads(
        (seal.root / "rtm-autoresearch-1659-reliability.json").read_bytes()
    )
    archive = json.loads((seal.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    assert (
        key == old["archive"] == archive["commitment"] and old["source"] == fault.LOCK
    )
    with np.load(fault.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == key and str(f["parent"]) == fault.LOCK
        assert tuple(f["conditions"]) == fault.CONDITIONS
        assert tuple(f["weightNames"]) == ("clean", "fault", "reset", "replay")
        names = f["readers"].tolist()
        assert set(names) == set(seal.MODELS) | set(trial.mix.bounds.REFERENCE)
        p = f["forecasts"].reshape(6, 6, 8, 32, 64)
        w = f["weights"].reshape(6, 4, 8, 32, 64, 3)
        assert p.min() >= 0 and p.max() <= 1 + 1e-12 and w.min() >= 0
        np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12, rtol=0)
    records = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        assert seal.sha(path) == archive["outcomes"][str(v)]["sha256"]
        arc = b.fresh.read(path)
        assert arc["publication"] == trial.mix.bounds.HEAD
        records.append(trial.mix.bounds.trial.decode(v, e, arc, key)[0])
    counts = score.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        valid = np.array([e["matched"] for e in items[sl]], bool)
        assert (valid.reshape(4, 2, 16).sum(-1) == 8).all()
        y = np.stack(records[sl])[valid]
        out = {}
        for j, m in enumerate(names):
            a = p[j, :, sl][:, valid]
            g = w[j, :, sl][:, valid]
            for k, mode in enumerate(("audit", "constant")):
                assert (
                    abs(
                        ((a[k] - y) ** 2).mean()
                        - old["panels"][name]["brier"][m + "_" + mode]
                    )
                    < 1e-12
                )
            out[m] = measure(a, g, y, counts)
        panels[name] = out
    return {
        "run": 1661,
        "newTargets": 0,
        "source": lock,
        "archive": key,
        "primary": trial.PRIMARY,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))
