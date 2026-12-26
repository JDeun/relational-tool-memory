"""R1856. Cross frozen choices and forecasts without changing the inspection budget."""

import json

import numpy as np
import rtm_trust_analog_benefit_score as study
import torch

fit, prior = study.fit, study.prior
LOCK = "20373cc2e675858c58eaa18d802b0820781d3306d705f14d195668a2a054dedd"
REF = "fe36ca9cfa87563a67644ee4e846a24eb71d633aa0a1444368042e4a86edd4e9"
ARMS = ("internal", "direct", "permuted")


def mean(a):
    b = 0.9 * a[0] + 0.1 * a[1]
    return (0.5 * b[0] + 0.5 * b[1:].mean(0)).reshape(-1, 7)


def cross(ctx, s, p, hit, params, y):
    choices = {}
    predictions = {}
    for k in (*ARMS, "q"):
        i = 0 if k == "q" else study.ARMS.index(k)
        v = np.zeros_like(s[i]) if k == "q" else s[i]
        mass = fit.fit.calibrated(ctx, torch.from_numpy(v)).numpy()
        pred = prior.policy(mass, p, hit, 0.1)
        if k != "q":
            _, choices[k] = study.apply(fit.cases(mass, p, 0.1), params[i], hit)
        predictions[k] = {
            mode: (pred[mode] - y.ravel()) ** 2 for mode in ("history", "current")
        }
    choices["current"] = np.ones_like(choices["internal"])
    choices["history"] = ~choices["current"]
    losses = {
        a: {
            b: mean(np.where(current, x["current"], x["history"]))
            for b, x in predictions.items()
        }
        for a, current in choices.items()
    }
    return losses, {k: mean(v) for k, v in choices.items()}


def panel(losses, rates, stage, sel, draws, ref):
    def summary(x):
        return {
            "overall": float(x[sel].mean()),
            "byStage": [float(x[t].mean()) if t.any() else None for t in masks],
        }

    masks = [sel[:, None] & (stage == t) for t in range(5)]
    effects = {}
    target = losses["internal"]["q"]
    for k in ("current", "direct", "permuted", "history", "readout"):
        gap = (
            target - losses["internal"]["internal"]
            if k == "readout"
            else losses[k]["q"] - target
        )
        stat = prior.phase.grade.source.grade.compare(gap[sel].mean(1), draws)
        effects[k] = summary(gap) | {"bounds": stat["bounds"]}
    np.testing.assert_allclose(
        (losses["current"]["q"] - losses["internal"]["internal"])[sel].mean(),
        effects["current"]["overall"] + effects["readout"]["overall"],
        atol=1e-12,
        rtol=0,
    )
    for arm in ARMS:
        for action, name in (
            (arm, "ridge"),
            ("current", "current"),
            ("history", "history"),
        ):
            row = ref[arm + "_" + name]
            stat = summary(losses[action][arm])
            assert abs(stat["overall"] - row["brier"]) < 1e-12
            for t, v in enumerate(stat["byStage"]):
                if v is not None:
                    assert abs(v - row["byStage"][str(t)]["tool"]) < 1e-12
    for a, k in (("current", "q_current"), ("history", "q_none")):
        assert abs(losses[a]["q"][sel].mean() - ref[k]["brier"]) < 1e-12
    return {
        "rates": {k: summary(x) for k, x in rates.items()},
        "effects": effects,
        "events": [int(t.sum()) for t in masks],
        "cells": {
            a: {k: summary(x) for k, x in table.items()} for a, table in losses.items()
        },
    }


def report():
    root = fit.mem.data.root
    sha = fit.mem.data.seal.sha
    path = root / "rtm-autoresearch-1855-benefit.json"
    assert sha(path) == REF and sha(fit.PATH) == LOCK
    assert sha(fit.run.PATH) == study.source.LOCK and sha(fit.fit.PATH) == fit.run.LOCK
    assert sha(fit.mem.PATH) == fit.run.learn.exp.LOCK
    ref = json.loads(path.read_text())["panels"]["mixture"]
    rows, ytrain = fit.mem.inputs()
    draws = prior.phase.grade.source.grade.score.draws()
    panels = {}
    with (
        np.load(fit.PATH, allow_pickle=False) as train,
        np.load(fit.run.PATH, allow_pickle=False) as f,
        np.load(fit.fit.PATH, allow_pickle=False) as old,
        np.load(fit.mem.PATH, allow_pickle=False) as bank,
    ):
        params = study.validate(train)
        for key, y, valid, stage in prior.phase.phases():
            s, p, hit = prior.verify(f, old, key, rows, ytrain, bank)
            losses, rates = cross(fit.fit.context(rows[key]), s, p, hit, params, y)
            for i, period in enumerate(("usual", "shifted")):
                name = key + "_" + period
                panels[name] = {}
                for label, m in (("matched", valid), ("mismatch", ~valid)):
                    sel = m & (np.arange(256) // 128 == i)
                    panels[name][label] = panel(
                        losses, rates, stage, sel, draws, ref[name]["0.1"][label]
                    )
    return {
        "run": 1856,
        "reference": REF,
        "training": LOCK,
        "development": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
