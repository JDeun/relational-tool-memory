"""R1097. Score conditional paths after fixing every observation time."""

import numpy as np
import rtm_age_fault_single as trial
import torch

b, prior = trial.b, trial.prior
old = trial.study.previous
LOCK = "41fbfa47c9ef95cfd840801d72041c295b82cc7539746c4f9f28f9b6826032a5"


def evaluate(z, steps, y, phase, off, confirmed, paired):
    assert phase.shape == y.shape == off.shape == confirmed.shape == z.shape[:-1]
    assert steps.shape == y.shape[:-1]
    # Only the fault at the selected instant is exposed to the simulated sensor.
    status = np.take_along_axis(phase, steps[..., None], axis=-1) == 2
    repeated = np.broadcast_to(status, y.shape)
    rates = {}
    for error in prior.RATES:
        pred, mass, _ = prior.sensor(z, repeated, error)
        loss = ((pred - y) ** 2 * mass).sum(0)
        d = (off - y) ** 2 - loss
        past = np.arange(64) < steps[..., None]
        assert (abs(d[past]) < 1e-10).all()
        if error == 0.5:
            np.testing.assert_allclose(d, 0, atol=1e-10, rtol=0)
        at = np.arange(64) == steps[..., None]
        a = prior.contrast(d, paired)
        c = prior.contrast((confirmed - y) ** 2 - loss, paired)
        rates[str(error)] = {
            "brier": float(loss.mean()),
            "vsOff": a,
            "vsConfirmed": c,
            "instantContribution": float((d * at).mean()),
            "laterContribution": float((d * (~past & ~at)).mean()),
            "pass": a["pass"] and c["pass"],
        }
    return {
        "checks": int(status.size),
        "faultsAtCheck": int(status.sum()),
        "rates": rates,
    }


def report():
    doc = b.fresh.read(trial.PATH)
    assert trial.digest(doc) == LOCK and doc["source"] == old.LOCK
    ref, _, _, plans, _ = old.load()
    idx = plans["immediate"][0].argmax(1)
    t = plans["immediate"][1][np.arange(len(idx)), idx]
    np.testing.assert_array_equal(t, doc["steps"])
    earlier = b.fresh.read(trial.study.PATH)
    assert trial.digest(earlier) == trial.trial.audited.LOCK
    shared = np.array(earlier["predictions"]["both"])
    raw = np.asarray(doc["paths"])
    assert raw.shape == (192, 64, 4)
    results = {}
    for name, (_, y, phase) in trial.study.full.score.controls().items():

        def shape(x, k=name):
            return old.base.shape(x, k)

        z = np.stack([shape(raw[..., i]) for i in range(4)], -1)
        steps = shape(np.broadcast_to(t[:, None], ref.shape))[..., 0]
        results[name] = evaluate(
            z, steps, y, phase, shape(ref), shape(shared), name == "pairs"
        )
    return {
        "run": 1097,
        "paths": LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
        "diagnosticOnly": True,
        "panels": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
