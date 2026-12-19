"""R1858. Exact bounds on using the answer of a fixed historical check."""

import json

import numpy as np
import rtm_trust_analog_benefit_cross as cross
import torch

fit, prior, study = cross.fit, cross.prior, cross.study
REF = "f13225ae0d812ad7c610c32285062fa4f984d9c7a650e7fd8a2a7af0e942f08b"


def bounds(masked, actual, history, y):
    diff = actual - masked
    result = {}
    for label, take in (("selected", history), ("any", np.ones_like(history))):

        def gain(t):
            return diff * (2 * t - actual - masked)

        # The choice can depend on each scenario. The common label cannot.
        both = [cross.mean(np.maximum(0, gain(t)) * take) for t in (0, 1)]
        truth = np.where(y, both[1], both[0])
        check = (masked - y.ravel()) ** 2 - (actual - y.ravel()) ** 2
        np.testing.assert_allclose(
            cross.mean(take * np.maximum(0, check)), truth, atol=1e-12, rtol=0
        )
        result[label] = truth
        result[label + "BestLabel"] = np.maximum(*both)
        result[label + "Raw"] = cross.mean(check * take)
    assert (result["selected"] <= result["any"] + 1e-14).all()
    return result


def estimate(ctx, s, p, hit, coef, y):
    mass = fit.fit.calibrated(ctx, torch.from_numpy(s)).numpy()
    cases = fit.cases(mass, p, 0.1)
    _, now = study.apply(cases, coef, hit)
    pred = prior.policy(mass, p, hit, 0.1)
    return bounds(pred["none"], pred["history"], ~now, y)


def report():
    sha = fit.mem.data.seal.sha
    path = fit.mem.data.root / "rtm-autoresearch-1857-mask.json"
    assert sha(path) == REF and sha(fit.PATH) == cross.LOCK
    assert sha(fit.run.PATH) == study.source.LOCK and sha(fit.fit.PATH) == fit.run.LOCK
    assert sha(fit.mem.PATH) == fit.run.learn.exp.LOCK
    ref = json.loads(path.read_text())["panels"]
    rows, ytrain = fit.mem.inputs()
    panels = {}
    with (
        np.load(fit.PATH, allow_pickle=False) as train,
        np.load(fit.run.PATH, allow_pickle=False) as f,
        np.load(fit.fit.PATH, allow_pickle=False) as old,
        np.load(fit.mem.PATH, allow_pickle=False) as bank,
    ):
        params = study.validate(train)
        for key, y, valid, _ in prior.phase.phases():
            s, p, hit = prior.verify(f, old, key, rows, ytrain, bank)
            ctx = fit.fit.context(rows[key])
            data = {
                k: estimate(ctx, v, p, hit, c, y)
                for k, v, c in zip(study.ARMS, s, params, strict=True)
            }
            for i, period in enumerate(("usual", "shifted")):
                name = key + "_" + period
                panels[name] = {}
                for label, m in (("matched", valid), ("mismatch", ~valid)):
                    sel = m & (np.arange(256) // 128 == i)
                    out = panels[name][label] = {}
                    for k, values in data.items():
                        out[k] = {
                            col: float(a[sel].mean()) for col, a in values.items()
                        }
                        assert (
                            abs(
                                out[k]["selectedRaw"]
                                - ref[name][label][k]["masked"]["gain"]
                            )
                            < 1e-12
                        )
    return {
        "run": 1858,
        "reference": REF,
        "training": cross.LOCK,
        "development": True,
        "oracle": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
