"""R1986. Is there enough signal to learn how far a correction propagates?"""

import json

import numpy as np
import rtm_carry_delivery_propagation as study
import torch

trial = study.study.trial
old = study.bound
LOCK = "f605199d5a7c8f95e6f961f5b49b18a61d896dcfd3d13e210610a4347f955518"


def report():
    ref = study.PATH.with_name("rtm-autoresearch-1931-stopping.json")
    assert (
        study.study.tree.sha(study.PATH) == LOCK
        and study.study.tree.sha(ref) == old.SCORE
    )
    prev = json.loads(ref.read_text())
    _, base, p, local, decisions = study.verify()
    _, _, matched, y, phase, novel = trial.prior.prev.source.direct.load()
    groups = trial.masks(base, matched, phase, novel)
    paired = trial.prior.prev.paired
    draws = paired.draws()
    prob = trial.scenarios()
    results = []
    for i, target in enumerate(y.reshape(-1, 64)):
        pred, e = study.forecasts(base, p, local, i, decisions)
        assert np.isin(target, [0, 1]).all()
        loss = (pred - target) ** 2
        gain = loss[1] - loss[0]
        terms = np.stack(
            [
                *loss,
                gain * (e == 0)[:, None],
                gain * (e == 1)[:, None],
                (-gain).clip(min=0),
            ]
        )
        results.append(np.einsum("ci,ait->cat", prob, terms, optimize=True))
    values = np.stack(results, axis=2).reshape(len(prob), 6, 3, 128, 64)
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), rtol=0, atol=1e-12
    )
    rows = {}
    for case, (joint, solo, omit, clean, corrected, upper) in zip(
        trial.CASES, values, strict=True
    ):
        before = prev["rows"][case]
        np.testing.assert_allclose(solo - joint, clean + corrected, rtol=0, atol=1e-12)
        for key, v in (("adaptive", joint), ("mixture", omit)):
            assert abs(v.mean() - before["brier"][key]) < 1e-12
        original = paired.estimate(omit - joint, draws, groups["all"])
        np.testing.assert_allclose(
            original["bounds"],
            before["effects"]["mixture"]["all"]["bounds"],
            rtol=0,
            atol=1e-12,
        )

        def summarise(x):
            return {
                "all": paired.estimate(x, draws, groups["all"]),
                "panels": x.mean((1, 2)).tolist(),
            }

        rows[case] = {
            "joint": float(joint.mean()),
            "local": float(solo.mean()),
            "omit": float(omit.mean()),
            "gain": summarise(solo - joint),
            "confirmed": summarise(clean),
            "corrected": summarise(corrected),
            "upperVsJoint": upper.mean((1, 2)).tolist(),
            "protected": {
                k: paired.estimate(solo - joint, draws, groups[k])
                for k in trial.PROTECT
            },
        }
    mix = rows["mixture"]
    return {
        "run": 1986,
        "source": LOCK,
        "reference": old.SCORE,
        "development": True,
        "newTargets": 0,
        "rows": rows,
        "predictionMet": mix["gain"]["all"]["mean"] > 0
        and rows["persistent"]["gain"]["all"]["mean"]
        > rows["iid20"]["gain"]["all"]["mean"]
        and min(mix["upperVsJoint"]) < 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), allow_nan=False, sort_keys=True, indent=2))
