"""R1466. Compare one-receipt interventions after frozen choices and signed replies."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_group_replay_score as previous
import rtm_trust_one_receipt_open as stage
import torch

trial, b, digest = stage.trial, stage.b, stage.digest
plan = stage.plan
PRIMARY = plan.PRIMARY


def inputs(head):
    trial.verify.publication(
        [
            stage.PATH,
            plan.PATH,
            plan.fit.PATH,
            plan.fit.four.PATH,
            Path(stage.__file__),
            Path(plan.__file__),
            Path(__file__),
        ],
        head,
    )
    doc = b.fresh.read(stage.PATH)
    frozen = b.fresh.read(plan.PATH)
    assert doc["run"] == 1465 and doc["choices"] == digest(frozen)
    assert doc["selectedChecks"] == 6400
    assert doc == stage.run(doc["publication"])
    arms = stage.resolve(frozen, doc["answers"])
    assert doc["predictions"] == {k: digest(v.tolist()) for k, v in arms.items()}
    flags = np.asarray(doc["truthForAudit"])
    arms["none"] = np.asarray(frozen["direct"])
    truth = flags[:, 0].astype(int) + 2 * flags[:, 1].astype(int)
    source = b.fresh.read(plan.fit.four.PATH)["held"]
    p = np.asarray(source["forecast"])
    arms["both"] = p[np.arange(256), :, truth]
    acts = {k: np.asarray(v["actions"]) for k, v in frozen["policies"].items()}
    return doc, arms, flags, acts


def evaluate(arms, y, phase, flags, acts, counts, primary=PRIMARY):
    assert len(arms) == 27 and all(
        a.shape == y.shape == (8, 16, 64) and a.min() >= 0 and a.max() <= 1
        for a in arms.values()
    )
    loss = {k: (p - y) ** 2 for k, p in arms.items()}
    loss["coin"] = 0.5 * (loss["always_a"] + loss["always_b"])
    main = loss[primary]
    vs = {
        k: trial.grade.compare(v - main, counts)
        for k, v in loss.items()
        if k != primary
    }
    ref = loss["off"]
    old = flags[..., 0]
    groups = {
        k: float((ref - main)[mask].mean())
        for k, mask in (
            ("matched", old),
            ("wrong", ~old),
            ("ruleReturn", phase == 3),
            ("channelReturn", phase == 4),
        )
    }
    excess = {
        k: float((main - loss["always_a"])[mask].mean())
        for k, mask in (("matched", old), ("wrong", ~old))
    }
    guard = min(groups.values()) >= 0 and max(excess.values()) <= 0.0005
    summary = {}
    for k, actions in acts.items():
        diff = (actions != acts[primary]).any(-1)
        t, j = actions.reshape(-1, 2).T
        np.testing.assert_array_equal(arms[k][~diff], arms[primary][~diff])
        summary[k] = {
            "different": int(diff.sum()),
            "families": diff.reshape(2, 4, 16).sum((0, 2)).tolist(),
            "first": int((t == 0).sum()),
            "last": int((t == 63).sum()),
            "meanStep": float(t.mean()),
            "b": int(j.sum()),
        }

    def wins(v):
        return v["gain"] >= 0.0005 and v["bounds"][0] > 0 and min(v["families"]) > 0

    aux = wins(vs["none"])
    passed = (
        aux
        and guard
        and all(wins(v) for k, v in vs.items() if k not in ("none", "both"))
    )
    return {
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "vs": vs,
        "groupsVsOff": groups,
        "excess": excess,
        "decisions": summary,
        "vsNone": {
            k: trial.grade.compare(loss["none"] - v, counts)
            for k, v in loss.items()
            if k != "none"
        },
        "guard": guard,
        "pass": passed,
        "aux": aux,
    }


def report(head):
    doc, forecasts, flags, choices = inputs(head)
    original, base, y, phase, linked = previous.load()
    np.testing.assert_array_equal(flags[:, 0].reshape(16, 16), linked)
    arms = {k: v.reshape(16, 16, 64) for k, v in forecasts.items()}
    np.testing.assert_allclose(arms["none"], base["prior_compat"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        arms["always_a"],
        np.where(linked[..., None], base["force"], base["ignore"]),
        atol=1e-9,
        rtol=0,
    )
    counts = trial.grade.draws()
    panels = {}
    for name, start in (("usual", 0), ("shifted", 8)):
        sl = slice(start, start + 8)
        assert original["panels"][name] == trial.grade.grade(
            y[sl], linked[sl], phase[sl], {k: v[sl] for k, v in base.items()}, counts
        )
        panels[name] = evaluate(
            {k: v[sl] for k, v in arms.items()},
            y[sl],
            phase[sl],
            flags.reshape(16, 16, 2)[sl],
            {k: v.reshape(16, 16, 2)[sl] for k, v in choices.items()},
            counts,
        )
    return {
        "run": 1466,
        "primary": PRIMARY,
        "publication": head,
        "answers": digest(doc),
        "choices": doc["choices"],
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
        "aux": all(v["aux"] for v in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("publication")
    args = p.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.publication))
