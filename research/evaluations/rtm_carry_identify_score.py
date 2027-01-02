"""R1630. Attribute memory reuse to the original report or its confirmation."""

import numpy as np
import rtm_carry_identify as trial
import torch

LOCK = "5a8ffb6596d5304a56be3585070d049242516865b70ef545ad39ad02acc1c112"
SCORE = "ddc10f85ec6d73378a253ce429d8d7a0325b07c243b29a03f52f5fc91970310e"
b, prior = trial.b, trial.previous.prior


def load():
    assert b.decoder.sha256_file(trial.PATH) == LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["names"]) == trial.MODES
            and tuple(f["readers"]) == trial.trial.READERS
        )
        assert str(f["source"]) == trial.previous.LOCK
        assert (
            f["audit"].shape == (384, 8, 7) and abs(f["audit"][..., 4:6]).max() < 1e-10
        )
        return {
            m: dict(zip(trial.MODES, v, strict=True))
            for m, v in zip(trial.trial.READERS, f["predictions"], strict=True)
        }


def report():
    prev = prior.reference("1628-confirmation", SCORE)
    old = trial.previous.load()
    rule = trial.check.previous.load()
    preds = load()
    _, x, t, y, phase, novel = prior.direct.load()
    _, base = trial.study.timed.inputs()
    weights = prior.paired.draws()
    groups = prior.subsets(phase, t)
    models = {}
    for m in trial.study.split.MODELS:
        z = preds[m]
        extra = prior.controls(prev[m], "r1628", 426)
        refs = {
            "removed": base,
            "current": rule[m]["current"],
            "r1628": old[m]["support"],
        }
        for name in (m, "linear", "bilinear"):
            for key, v in preds[name].items():
                if name == m and key == "primary":
                    continue
                label = "identify_" + name + "_" + key
                assert label not in extra
                extra[label] = ((v - y) ** 2).mean((1, 2))
                if name == m:
                    refs[key] = v
                elif key == "primary":
                    refs[name] = v
        assert len(extra) == 441
        for name, key in (("current", "rule_" + m + "_current"), ("r1628", "r1628")):
            np.testing.assert_allclose(
                extra[key], ((refs[name] - y) ** 2).mean((1, 2)), rtol=0, atol=1e-12
            )
        row = prior.evaluate(z["primary"], extra, base, x, t, y, phase, novel)
        by = prior.stats(z["primary"], refs, y, groups, weights)
        null = prior.stats(
            refs["r1628"],
            {"positive": z["positive"], "agreement": z["agreement"]},
            y,
            groups,
            weights,
        )
        tests = {k: by["r1628"][k]["mean"] > 0 for k in ("all", "stable")}
        models[m] = row | {"paired": by, "confirmation": null, "predictions": tests}
    return {
        "run": 1630,
        "forecasts": LOCK,
        "controls": SCORE,
        "heldTargets": y.size,
        "newTargets": 0,
        "models": models,
        "predictionMet": all(
            all(models[m]["predictions"].values()) for m in ("olmo-1b", "qwen-2b")
        ),
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
