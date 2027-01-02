"""R2009. Score error probabilities and tool gains on identical sampled endpoints."""

import json

import numpy as np
import rtm_carry_delivery_endpoint as model
import rtm_carry_delivery_persistence_score as prior
import rtm_carry_delivery_replay_trial as trial
import torch

LOCK = "09782afcc6aca2a47e3d010fff0f01ba94b97e89fa4e300bee245a49f9f9d9c8"


def load():
    assert (
        model.sha(model.PATH) == LOCK
        and model.sha(model.train.source.PATH) == model.train.LOCK
    )
    with np.load(model.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == model.NAMES and str(f["source"]) == model.train.LOCK
        s, act, cond = f["scores"], f["choices"], f["conditional"]
    with np.load(model.train.source.PATH, allow_pickle=False) as f:
        loc, p, paths = f["test_sel"].astype(int), f["test_prob"], f["test_paths"]
        np.testing.assert_array_equal(paths, model.data.sample(384, 199602))
    valid = loc != 0
    np.testing.assert_array_equal(model.choose(s, valid), act)
    a, b = cond.T
    z = s[-1][valid]
    np.testing.assert_allclose(
        (1 - z) * a + z * b,
        np.broadcast_to(p[..., :1], loc.shape)[valid],
        atol=2e-12,
        rtol=0,
    )
    pred, selected = trial.decode(p, loc, act)
    return paths, loc, s, p[..., 0], pred, selected


def report():
    paths, loc, s, p, pred, selected = load()
    target, masks = trial.evidence()
    draws = prior.paired.draws()
    valid = loc != 0
    flags = (paths[..., None, None] >> np.maximum(loc - 1, 0)) & 1
    changed = selected > 0
    actual = (paths[None, :, :, None] >> np.maximum(selected - 1, 0)) & 1
    keep = (p - target) ** 2
    losses = (pred - target) ** 2
    weighted_error = (s - flags) ** 2 * valid
    cases = {}
    for name, w in trial.prior.WEIGHTS.items():
        den = trial.average(valid.sum(-1)[None], w)[0]
        errors = trial.average(weighted_error.sum(-1), w)
        tool = trial.average(keep - losses, w)
        count = trial.average(changed.astype(float), w)
        found = trial.average(changed * actual, w)
        rows = {}
        for j, k in enumerate(model.NAMES):
            gain = prior.paired.estimate(tool[j], draws, masks["all"])
            rows[k] = {
                "errorBrier": prior.ratio(errors[j], den, draws),
                "toolGain": gain,
                "toolPanels": tool[j].mean((1, 2)).tolist(),
                "rate": float(count[j].mean()),
                "fractionWrong": float(found[j].sum() / count[j].sum())
                if count[j].sum()
                else None,
            }
        cases[name] = {
            "rows": rows,
            "errorGain": {
                k: prior.ratio(errors[j] - errors[-1], den, draws)
                for j, k in enumerate(model.NAMES[:-1])
            },
            "keep": float(trial.average(keep[None], w).mean()),
        }
    ref = json.loads(trial.REFERENCE.read_text())
    assert model.sha(trial.REFERENCE) == trial.KEY
    for k, v in cases.items():
        assert abs(v["keep"] - ref["cases"][k]["brier"]["keep"]) < 1e-12
    mix = cases["mixture"]
    return {
        "run": 2009,
        "source": LOCK,
        "development": True,
        "newTargets": 0,
        "cases": cases,
        "predictionMet": all(v["bounds"][0] > 0 for v in mix["errorGain"].values())
        and min(mix["rows"]["posterior"]["toolPanels"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
