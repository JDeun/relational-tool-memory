"""R1491. Reuse the R1381 development targets only. Check R1466 and all fixed controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_scope_fit as train
import torch

grade = train.h.limit.grade
b, trial, scope = train.b, grade.trial, train.scope


def evaluate(arms, acts, flags, y, phase, counts):
    assert len(arms) == 40 and len(acts) == 38
    assert y.shape == phase.shape == (8, 16, 64)
    assert flags.shape == (8, 16, 2) and flags.dtype == bool
    assert np.isin(y, [0, 1]).all() and np.isin(phase, range(5)).all()
    assert all(
        v.shape == y.shape and 0 <= v.min() <= v.max() <= 1 for v in arms.values()
    )
    k = train.PRIMARY
    main = arms[k]
    loss = {name: (pred - y) ** 2 for name, pred in arms.items()}
    loss["coin"] = (loss["always_a"] + loss["always_b"]) * 0.5
    vs = {
        j: trial.grade.compare(r - loss[k], counts) for j, r in loss.items() if j != k
    }
    u = flags[..., 0]
    masks = {
        "matched": u,
        "wrong": ~u,
        "ruleReturn": phase == 3,
        "channelReturn": phase == 4,
    }

    def guard(candidate):
        return {
            n: float((loss[candidate] - loss[k])[m].mean()) for n, m in masks.items()
        }

    protection = {n: guard(n) for n in ("off", "scope_off")}
    excess = {n: -guard("always_a")[n] for n in ("matched", "wrong")}
    valid = (
        min(v for z in protection.values() for v in z.values()) >= 0
        and max(excess.values()) <= 0.0005
    )
    decision = {}
    for j, a in acts.items():
        changed = (a != acts[k]).any(-1)
        np.testing.assert_array_equal(main[~changed], arms[j][~changed])
        diff = (loss[j] - loss[k]).mean(2)
        decision[j] = {
            "different": int(changed.sum()),
            "better": int((diff > 1e-12).sum()),
            "worse": int((diff < -1e-12).sum()),
            "b": int(a[..., 1].sum()),
        }

    def wins(row):
        return (
            row["gain"] >= 0.0005 and row["bounds"][0] > 0 and min(row["families"]) > 0
        )

    return {
        "brier": {j: float(r.mean()) for j, r in loss.items()},
        "decisions": decision,
        "vs": vs,
        "meanVsCurrent": trial.grade.compare(
            loss["scope_current"] - loss["scope_mean"], counts
        ),
        "groups": protection,
        "excess": excess,
        "guard": valid,
        "aux": wins(vs["none"]),
        "pass": valid and all(wins(v) for j, v in vs.items() if j != "both"),
    }


def report(head):
    trial.verify.publication(
        [
            train.PATH,
            scope.PATH,
            Path(train.__file__),
            Path(scope.__file__),
            Path(__file__),
        ],
        head,
    )
    d = b.fresh.read(train.PATH)
    data = b.fresh.read(scope.PATH)
    assert d["run"] == 1490 and d["inputs"] == train.LOCK == train.digest(data)
    assert (
        d["ordinary"] == 0
        and d["off"] <= 1e-6
        and max(i["error"] for i in d["hooks"]) <= 1e-5
    )
    assert d["actions"] == train.decisions(data["held"], d["signals"])
    ref = json.loads(train.h.limit.REF.read_bytes())
    source, arms, flags, acts = grade.inputs(ref["publication"])
    assert ref["answers"] == train.digest(source)
    _, _, y, phase, linked = grade.previous.load()
    np.testing.assert_array_equal(linked.ravel(), flags[:, 0])
    baseline = b.fresh.read(scope.plan.PATH)
    base, conditional = map(np.array, (baseline["direct"], baseline["conditional"]))
    counts = trial.grade.draws()
    for name, v in d["actions"].items():
        a = np.array(v)
        assert (
            a.shape == (256, 2) and not a[:, 0].any() and np.isin(a[:, 1], [0, 1]).all()
        )
        acts[name] = a
        branch = scope.plan.paths(base, conditional, a)
        bit = flags[np.arange(256), a[:, 1]]
        arms[name] = np.where(bit[:, None], branch[..., 1], branch[..., 0])
    np.testing.assert_array_equal(acts["fixed_0"], acts["scope_current"])
    np.testing.assert_array_equal(arms["fixed_0"], arms["scope_current"])
    panels = {}
    for n, i in (("usual", 0), ("shifted", 8)):
        sl = slice(i, i + 8)
        arm = {k: v.reshape(16, 16, 64)[sl] for k, v in arms.items()}
        act = {k: v.reshape(16, 16, 2)[sl] for k, v in acts.items()}
        row = evaluate(arm, act, flags.reshape(16, 16, 2)[sl], y[sl], phase[sl], counts)
        for k, r in ref["panels"][n]["brier"].items():
            assert abs(row["brier"][k] - r) <= 1e-12
        panels[n] = row
    return {
        "run": 1491,
        "publication": head,
        "inputs": train.digest(d),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
        "aux": all(v["aux"] for v in panels.values()),
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("publication")
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.parse_args().publication))
