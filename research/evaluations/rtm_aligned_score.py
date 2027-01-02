"""R982/983. Evaluate committed paired forecasts under the original safeguards."""

import numpy as np
import rtm_aligned_controls as controls
import torch

direct, b, trial = controls.direct, controls.b, controls.trial
INPUT = "c11c61e2e1edbd8a3f9cf61ec86763432a69469fff1599f6af193cae63faf6ea"
PRED = "a3e47aeae87c68d41d1514c3748e317f5279d5f7da0872b2ffea87f1ca334330"


def verify():
    data = b.fresh.read(controls.bundle)
    lock = b.fresh.read(controls.path)
    assert (
        lock["inputs"] == INPUT == trial.digest(data) == trial.digest(controls.inputs())
    )
    assert trial.digest(lock) == PRED == trial.digest(controls.predictions(data))
    return data, {k: np.asarray(v) for k, v in lock["predictions"].items()}


def evaluate(preds, names):
    _, joint, matched, y, phase, novel = direct.load()
    base = preds["removed"]
    np.testing.assert_array_equal(base, joint[..., 1].sum(-1))
    losses = {k: (p - y) ** 2 for k, p in preds.items()}
    stable = (phase == 0).all(-1)
    assert (stable.sum(-1) == 64).all()
    rows = {}
    for name in names:
        extra = {k: v.mean((1, 2)) for k, v in losses.items() if k != name}
        row = direct.compare(preds[name], base, y, matched, phase, novel, extra)
        changes = {}
        for i, k in enumerate(direct.phases.IDS):
            changes[k] = {
                ctrl: float((loss[i] - losses[name][i])[stable[i]].mean())
                for ctrl, loss in losses.items()
                if ctrl != name
            }
        rows[name] = row | {"stableGains": changes}
    return rows


def report():
    _, preds = verify()
    rows = evaluate(preds, ("alignedLinear", "alignedBilinear"))
    return {
        "run": 982,
        "inputs": INPUT,
        "predictions": PRED,
        "results": rows,
        "pass": rows["alignedBilinear"]["pass"],
        "newTargets": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
