"""R911. Paired evaluation of shared, cause-specific reweighting on frozen histories."""

import json

import numpy as np
import rtm_cause_mixture as source
import rtm_cause_mixture_fit as fit
import torch

full, b, trial = source.full, source.b, source.trial
phases = full.phases
DIGEST = "5c3954392066b12598d721a091428881d2cf246699789fb3997a285b31c78357"


def load():
    data = b.fresh.read(full.ROOT / "rtm-autoresearch-911-inputs.json.gz")
    assert trial.digest(data) == DIGEST
    np.testing.assert_array_equal(data["steps"], source.indices())
    assert all(set(r) == {"version", "x"} for r in data["sets"][4:])
    mass, t, y, phase, novel, ref = source.diagnostic.inputs()
    checked = source.select(mass, t)
    np.testing.assert_array_equal(
        checked, np.asarray([s["x"] for s in data["sets"][4:]]).reshape(checked.shape)
    )
    assert ref["attemptDigest"] == data["heldIDs"]
    return data, checked, t, y, phase, novel


def forecast(joint, scores):
    w = np.exp(scores - scores.max(-1, keepdims=True))
    mass = w[..., None] * joint
    return mass[..., 1].sum(-1) / mass.sum((-1, -2))


def compare(pred, base, y, t, phase, novel, extra, *, original=None):
    baseline = (base - y) ** 2
    reference = baseline if original is None else (original - y) ** 2
    loss = (pred - y) ** 2
    delta = baseline - loss
    by = phases.gain_groups(loss, baseline, t, phases.phase_masks(phase))
    fixed = json.loads((full.ROOT / "rtm-autoresearch-908-phases.json").read_bytes())
    indices = (
        np.arange(4)[None, :, None],
        np.random.default_rng(90801).integers(4, size=(50000, 4, 4)),
    )
    rows = {}
    for i, k in enumerate(phases.IDS):
        previous = fixed["panels"][k]["brier"]
        np.testing.assert_allclose(
            reference[i].mean(), previous["verified"], rtol=0, atol=1e-10
        )
        best = min(previous.values())
        score = float(loss[i].mean())
        margins = {
            "best908": best - score,
            **{z: float(value[i] - score) for z, value in extra.items()},
        }
        blocks = delta[i].reshape(4, 4, -1).mean(-1)
        limits = np.quantile(blocks[indices].mean((1, 2)), [0.025, 0.975])
        unseen = float(delta[i, novel[i]].mean())
        rows[k] = {
            "brier": score,
            "gain": float(delta[i].mean()),
            "bounds": limits.tolist(),
            "novel": unseen,
            "matched": float(delta[i, t[i]].mean()),
            "unmatched": float(delta[i, ~t[i]].mean()),
            "margins": margins,
            "pass": bool(
                min(margins.values()) >= 0.0005 and limits[0] > 0 and unseen >= 0
            ),
        }
    protected = min(
        by[k]["matched"]
        for k in ("returnedRule", "returnedInspection", "inspectionFault")
    )
    return {
        "panels": rows,
        "phases": by,
        "pass": all(v["pass"] for v in rows.values())
        and by["changedRule"]["matched"] >= 0.001
        and protected >= -0.0005,
    }


def controls(data, joint):
    methods = {
        "constant": None,
        "linear": full.score.base.linear,
        "bilinear": full.score.base.bilinear,
    }
    prev, now = fit.inputs(data["sets"][4:], "cpu")
    predictions, audit = {}, {}
    for k, fn in methods.items():
        w, history = fit.fit(data, fn, "cpu", fn is None)
        assert w.norm() > 0
        if fn is None:
            logits = w.expand(len(prev), 3)
            prob = fit.mixture(now, logits)
        else:
            prob, logits = fit.predict(fn, prev, now, w)
            assert not logits[::64].any()
            assert not fit.predict(fn, prev, now, torch.zeros_like(w))[1].any()
            assert not fit.predict(fn, now, now, w)[1].any()
            for i in (1, 2):
                p, s = fit.predict(fn, prev.roll(i, 1), now.roll(i, 1), w)
                torch.testing.assert_close(p, prob, atol=1e-12, rtol=0)
                torch.testing.assert_close(s, logits.roll(i, 1), atol=0, rtol=0)
        scores = logits.numpy().reshape(joint.shape[:-1])
        pred = forecast(joint, scores)
        np.testing.assert_allclose(pred.ravel(), prob.numpy(), atol=1e-7, rtol=0)
        predictions[k] = pred
        audit[k] = {
            "matrix": w.tolist(),
            "loss": history,
            "peakLogWeight": float(logits.abs().max()),
        }
    return predictions, audit


def run():
    data, joint, t, y, phase, novel = load()
    pred, audit = controls(data, joint)
    base = joint[..., 1].sum(-1)
    constant = (pred["constant"] - y) ** 2
    results = {}
    for k, p in pred.items():
        extra = {} if k == "constant" else {"constant": constant.mean((1, 2))}
        results[k] = compare(p, base, y, t, phase, novel, extra)
    return {
        "run": 911,
        "inputs": DIGEST,
        "trainPool": 8192,
        "trainingObservations": 2048,
        "uniqueTrainingRows": len(np.unique(data["steps"])),
        "newTargets": 0,
        "heldTargets": y.size,
        "training": audit,
        "results": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())
