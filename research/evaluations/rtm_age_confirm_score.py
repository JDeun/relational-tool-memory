"""R1078. Score only the chosen one-slot update against signed degraded histories."""

import numpy as np
import rtm_age_confirm_replay as verified
import torch

signed = verified.signed
early = signed.pre.early
old = early.old
base = old.base
LOCK = "5fa9aad8c9f9f16689b1fc0e6a1849d13f2cbb1a1b195f8640ae29d1a65f0923"


def load():
    saved = verified.b.fresh.read(signed.full.PATH)
    raw = verified.b.fresh.read(signed.RAW)
    plan = verified.b.fresh.read(signed.pre.PATH)
    record = verified.b.fresh.read(verified.PATH)
    assert verified.digest(record) == LOCK
    assert verified.digest(raw) == record["observations"]
    assert verified.digest(plan) == raw["choices"] == record["choices"] == signed.LOCK
    assert verified.digest(saved) == plan["source"] == signed.full.LOCK
    rows = plan["entries"]
    times = np.array([r["steps"] for r in rows])
    index = np.array([r["first"] for r in rows])
    pick = np.eye(4)[index]
    altered = np.array([r["values"] for r in rows]) != np.array(
        [v["replies"] for v in raw["entries"]]
    )
    late = np.broadcast_to(times[:, 3:], times.shape)
    plans = {
        k: (np.array([r["late"][k] for r in rows]), late)
        for k in ("uniform", "posterior", "disagreement")
    }
    plans.update(
        {
            "immediate": (pick, times),
            "delay": (pick, late),
            "randomArrival": (np.ones_like(pick) / 4, times),
        }
    )
    reference = np.asarray(saved["forecasts"]["reassess"])
    repaired = np.asarray(record["corrected"])
    assert repaired.shape == (192, 4, 64) and reference.shape == (192, 64)
    unchanged = (~altered[..., None]) | (np.arange(64) < times[..., None])
    np.testing.assert_array_equal(
        repaired[unchanged],
        np.broadcast_to(reference[:, None], repaired.shape)[unchanged],
    )
    for weights, when in plans.values():
        assert (weights >= 0).all() and (when >= times).all()
        np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12, rtol=0)
    return reference, repaired, altered, plans, raw["profiles"]


def gain_matrix(no, yes, weights, when):
    v = (no[:, None, :] - yes) * (np.arange(no.shape[-1]) >= when[..., None])
    return (weights[..., None] * v).sum(1)


def deltas(ref, changed, plans, *, targets=None):
    if targets is None:
        targets = signed.full.score.controls()
    panels = {}
    for k, (_, y, phase) in targets.items():
        paired = k == "pairs"
        sl = slice(128) if paired else slice(128, None)
        target = (
            y.transpose(0, 3, 1, 2, 4).reshape(128, 64) if paired else y.reshape(64, 64)
        )
        no = (ref[sl] - target) ** 2
        yes = (changed[sl] - target[:, None]) ** 2
        np.testing.assert_allclose(
            no.mean(), ((base.shape(ref, k) - y) ** 2).mean(), atol=1e-12, rtol=0
        )
        gains = {"none": np.zeros_like(no)}
        for name, (prob, t) in plans.items():
            gains[name] = gain_matrix(no, yes, prob[sl], t[sl])
        panels[k] = no, yes, gains, phase
    return panels


def arrange(v, paired):
    return (
        v.reshape(2, 2, 4, 8, 64).transpose(0, 2, 3, 1, 4)
        if paired
        else v.reshape(4, 2, 8, 64)
    )


def report():
    ref, corrected, altered, plans, profiles = load()
    panels = {}
    for k, (no, _, gains, phase) in deltas(ref, corrected, plans).items():
        paired = k == "pairs"
        sl = slice(128) if paired else slice(128, None)
        comparisons = {}
        for name, v in gains.items():
            if name == "immediate":
                continue
            result = old.inference.compare(
                arrange(gains["immediate"] - v, paired), paired
            )
            result["pass"] = bool(
                result["gain"] >= 0.0005
                and result["bounds"][0] > 0
                and min(result["families"]) >= 0
            )
            comparisons[name] = result
        hits = {
            name: float((prob[sl] * altered[sl]).sum(1).mean())
            for name, (prob, t) in plans.items()
        }
        panels[k] = {
            "hit": hits,
            "profiles": int(altered[sl].size),
            "different": int(altered[sl].sum()),
            "distribution": np.bincount(altered[sl].sum(1), minlength=5).tolist(),
            "vs": comparisons,
            "brier": {name: float((no - v).mean()) for name, v in gains.items()},
            "gainVsNone": {name: float(v.mean()) for name, v in gains.items()},
            "phases": [
                float(arrange(gains["immediate"], paired)[phase == i].mean())
                for i in range(5)
            ],
            "pass": all(
                comparisons[n]["pass"] for n in ("posterior", "delay", "randomArrival")
            ),
        }
    return {
        "run": 1078,
        "newTargets": 0,
        "heldTargets": 12288,
        "profiles": profiles,
        "forecasts": LOCK,
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    verified.b.decoder.print_report(report())
