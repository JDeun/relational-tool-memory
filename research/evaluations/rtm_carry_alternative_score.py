"""R1631. Expectations within the specified filter, not realized intervention gains."""

import numpy as np
import rtm_carry_alternative as trial
import torch

LOCK = "7b23c81fcd5dc680f761cccada0a73692db7935c9a4ae1c65279560689e08b41"


def report():
    assert trial.b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == trial.NAMES and tuple(f["labels"]) == trial.METRICS
        expected = f["expected"]
        assert expected.shape == (384, 8, 7, 3)
        np.testing.assert_allclose(
            f["actions"] @ f["metrics"], expected, rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            f["replies"].sum((-1, -2, -3)), 1.0, rtol=0, atol=1e-12
        )
        assert (np.diff(f["steps"], axis=1) > 0).all() and np.isin(
            f["points"], trial.POINTS
        ).all()
        same = f["metrics"][:, :, 0, 0]
        potential = f["metrics"][:, :, 1:, 0].max(-1) > 1e-12
        assert same.max() <= 1e-12
    mean = expected.mean(1)
    rows = {}
    for j, name in enumerate(trial.NAMES):
        scores = mean[:, j]
        delta = scores - mean[:, 0]
        rows[name] = {
            "mean": dict(zip(trial.METRICS, scores.mean(0).tolist(), strict=True)),
            "panels": scores.reshape(3, 128, 3).mean(1).tolist(),
            "historiesBetter": (delta > 1e-12).sum(0).tolist(),
            "historiesWorse": (delta < -1e-12).sum(0).tolist(),
            "meanDelta": delta.mean(0).tolist(),
        }
    return {
        "run": 1631,
        "assumption": "modelExpectationOnly",
        "source": LOCK,
        "histories": len(mean),
        "steps": int(potential.size),
        "alternatives": int(potential.sum()),
        "byPanel": potential.reshape(3, -1).sum(-1).tolist(),
        "maxSameBits": float(same.max()),
        "newTargets": 0,
        "results": rows,
        "predictionMet": bool(
            potential.mean() >= 0.5 and rows["separate"]["meanDelta"][2] > 0
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())
