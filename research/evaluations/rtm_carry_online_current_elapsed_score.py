"""R2212. Analyze within-path switches and the benefit of feature updates."""

import json
import sys

import numpy as np
import rtm_carry_online_current_elapsed as trial
import torch

prior = trial.previous
review = prior.review
LOCK = "99eb45bb94c821ed3a75adff19680e327ad448fdc47a7154ea089119b4a20b17"


def switching(s, possible, threshold):
    active = possible.any(-1)
    up = ((s > threshold) & possible).any(-1)
    down = ((s < -threshold) & possible).any(-1)
    w = review.select.WEIGHT
    assert active.any()
    return float(((up & down) @ w).sum() / (active @ w).sum())


def validate(lock):
    assert trial.model.sha(trial.PATH) == lock
    assert trial.model.sha(trial.trial.PATH) == LOCK
    assert trial.model.sha(trial.trial.WEIGHTS) == trial.WEIGHT
    doc = trial.trial.data.load(prior.controls.gate.scalar.LOCK)
    use = doc["test_use"]
    x = trial.trial.pairs(doc["test_x"], use)
    b = trial.time_only(x)
    with (
        np.load(trial.PATH) as f,
        np.load(trial.trial.PATH) as g,
        np.load(trial.trial.WEIGHTS) as w,
    ):
        assert tuple(f["names"]) == trial.NAMES and tuple(f["modes"]) == trial.MODES
        assert str(f["source"]) == LOCK and str(f["weights"]) == trial.WEIGHT
        assert f["checks"].shape == (3,) and abs(f["checks"]).max() < 1e-10
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        extra = f["timeOnly"]
        assert np.isfinite(extra).all()
        z = trial.model.write(b, torch.from_numpy(w["direct"]))
        product = z[..., 0] * z[..., 1]
        diff = product[:, ::2] - product[:, 1::2]
        direct = diff[:, 3] - diff.mean(-1)
        mlp = trial.trial.data.fit.scores(None, b, "mlp", torch.from_numpy(w["mlp"]))
        for j, ref in enumerate((direct, mlp), 1):
            np.testing.assert_allclose(extra[j], ref.numpy(), atol=1e-10, rtol=0)
        s, p = trial.rebuild(doc, g["raw"][:3], extra)
        np.testing.assert_array_equal(p, f["forecast"])
        np.testing.assert_allclose(p[0], g["forecast"][:3], atol=1e-12, rtol=0)
    with np.load(trial.trial.data.trial.inputs.PATH) as f:
        for arr in (s, p):
            for v in arr.reshape(-1, *use.shape):
                assert (
                    trial.trial.data.trial.inputs.twin.prior.prefix.audit(
                        v, f["test_steps"], f["test_flips"]
                    )[1]
                    < 1e-10
                )
    return s, p, use & (abs(doc["test_keep"] - doc["test_base"]) > 1e-12)


def report(lock):
    s, p, possible = validate(lock)
    risk, masks = review.previous.risks(p.reshape(-1, *possible.shape))
    risk = risk.reshape(3, 3, *risk.shape[1:])
    draws = review.paired.draws()
    rows = {}
    for j, name in enumerate(trial.NAMES):
        path = {}
        for i, k in enumerate(trial.MODES):
            coef = np.tanh(s[i, j])
            path[k] = {
                "switch": switching(coef, possible, 1e-12),
                "switch01": switching(coef, possible, 0.01),
                "brier": float(risk[i, j].mean()),
            }
        for a, b, k in (
            (0, 1, "fullOverTime"),
            (0, 2, "fullOverUpdate"),
            (2, 1, "updateOverTime"),
        ):
            path[k] = {
                phase: review.paired.estimate(
                    risk[b, j] - risk[a, j], draws, masks[phase]
                )
                for phase in ("all", "returnedRule")
            }
        rows[name] = path
    primary = rows["internal"]["fullOverTime"]
    return {
        "run": 2212,
        "source": lock,
        "paired": LOCK,
        "draws": len(draws),
        "histories": int(possible.any((1, 2)).sum()),
        "paths": int(possible.any(-1).sum()),
        "rows": rows,
        "supported": all(v["bounds"][0] > 0 for v in primary.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
