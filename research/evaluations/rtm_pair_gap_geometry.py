"""R910. Project known-cause forecasts on the record inclusion/exclusion segment."""

import json

import numpy as np
import rtm_pair_gap_cause_score as diagnostic
import torch

full, phases, b, trial = (
    diagnostic.full,
    diagnostic.phases,
    diagnostic.b,
    diagnostic.trial,
)


def project(start, stop, target):
    d = stop - start
    delta = target - start
    constant = np.abs(d) <= 1e-10
    sign = np.sign(d)
    behind = ~constant & (sign * delta < -1e-10)
    beyond = ~constant & (sign * (target - stop) > 1e-10)
    within = ~(constant | behind | beyond)
    groups = {
        "indistinguishable": constant,
        "pastInclusion": behind,
        "pastExclusion": beyond,
        "within": within,
    }
    assert (sum(groups.values()) == 1).all()
    closest = np.clip(target, np.minimum(start, stop), np.maximum(start, stop))
    return closest, groups


def inputs():
    data = b.fresh.read(full.ROOT / "rtm-autoresearch-909-inputs.json.gz")
    ref = json.loads((full.ROOT / "rtm-autoresearch-909-causes.json").read_bytes())
    assert trial.digest(data) == ref["inputs"]
    t, y, phase, novel, ids = phases.audit.load()
    assert ids == ref["attemptDigest"]
    mass = np.asarray([r["mass"] for r in data["sets"]]).reshape(3, 128, 64, 2, 3, 2)
    return mass, t, y, phase, novel, ref


def panel(base, off, target, y, subset, novel):
    closest, groups = project(base, off, target)
    den = ((target - base) ** 2)[subset].sum()
    residual = ((target - closest) ** 2)[subset].sum()
    assert den > 0 and 0 <= residual <= den + 1e-12
    loss = (y - closest) ** 2
    extra = loss - (y - target) ** 2
    blocks = extra[subset].reshape(4, 4, -1).mean(-1)
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )
    bounds = np.quantile(blocks[indices].mean((1, 2)), [0.025, 0.975])
    gain = (y - base) ** 2 - loss
    return {
        "n": int(subset.sum() * 64),
        "groups": {k: int(v[subset].sum()) for k, v in groups.items()},
        "squaredMove": float(den),
        "outsideSquared": float(residual),
        "fraction": float(residual / den),
        "fullGain": float((extra + gain)[subset].mean()),
        "projectedGain": float(gain[subset].mean()),
        "projectedNovel": float(gain[subset & novel].mean()),
        "projectionLoss": float(extra[subset].mean()),
        "bounds": bounds.tolist(),
    }


def report():
    mass, t, y, phase, novel, ref = inputs()
    pred, _, _ = diagnostic.estimates(mass, t, phase)
    base, oracle = pred["verified"], pred["knownCause"]
    off = mass[..., 0, :, 1].sum(-1)
    results = {}
    for i, name in enumerate(phases.IDS):
        assert (t[i].reshape(4, 4, 8).sum(-1) == 4).all()
        items = {
            k: panel(base[i], off[i], oracle[i], y[i], subset, novel[i])
            for k, subset in (("matched", t[i]), ("unmatched", ~t[i]))
        }
        assert (
            items["unmatched"]["fraction"] == 1
            and items["unmatched"]["projectedGain"] == 0
        )
        np.testing.assert_allclose(
            sum(r["fullGain"] for r in items.values()) / 2,
            ref["results"]["knownCause"]["panels"][name]["gain"],
            atol=1e-12,
            rtol=0,
        )
        results[name] = items
    return {
        "run": 910,
        "usesTruePhase": True,
        "newTargets": 0,
        "heldTargets": y.size,
        "inputs": ref["inputs"],
        "panels": results,
        "diagnosticPass": all(
            v["matched"]["fraction"] >= 0.5 and v["matched"]["bounds"][0] > 0
            for v in results.values()
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
