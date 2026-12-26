"""R1494. Verify both earlier score tables and score all nine additional branch policies."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_delegate as training
import rtm_trust_receipt_scope_limit as limit
import torch

prior, grade, trial, b = limit.prior, limit.grade, limit.trial, limit.b


def evaluate(arms, acts, flags, y, phase, counts):
    assert len(arms) == 49 and len(acts) == 47 and y.shape == (8, 16, 64)
    assert flags.shape == (8, 16, 2) and flags.dtype == bool
    assert np.isin(y, [0, 1]).all() and set(np.unique(phase)) == set(range(5))
    assert all(
        y.shape == v.shape and 0 <= v.min() <= v.max() <= 1 for v in arms.values()
    )
    k = training.PRIMARY
    loss = {j: (z - y) ** 2 for j, z in arms.items()}
    loss["coin"] = (loss["always_a"] + loss["always_b"]) * 0.5
    diffs = {j: v - loss[k] for j, v in loss.items() if j != k}
    comparisons = {j: trial.grade.compare(v, counts) for j, v in diffs.items()}
    decisions = {}
    for j, a in acts.items():
        different = (a != acts[k]).any(-1)
        np.testing.assert_array_equal(arms[k][~different], arms[j][~different])
        delta = (loss[j] - loss[k]).mean(2)
        decisions[j] = {
            "different": int(different.sum()),
            "better": int((delta > 1e-12).sum()),
            "worse": int((delta < -1e-12).sum()),
            "first": int((a[..., 0] == 0).sum()),
        }
    u = flags[..., 0]
    masks = {
        "matched": u,
        "wrong": ~u,
        "ruleReturn": phase == 3,
        "channelReturn": phase == 4,
    }
    guard = {
        j: {n: float(diffs[j][m].mean()) for n, m in masks.items()}
        for j in ("off", "scope_off", "always_a")
    }
    valid = (
        all(min(guard[j].values()) >= 0 for j in ("off", "scope_off"))
        and min(guard["always_a"][n] for n in ("matched", "wrong")) >= -0.0005
    )
    wins = {
        j: (r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) > 0)
        for j, r in comparisons.items()
    }
    return {
        "pass": valid and all(v for j, v in wins.items() if j != "both"),
        "aux": wins["none"],
        "guard": valid,
        "groups": guard,
        "vs": comparisons,
        "decisions": decisions,
        "brier": {j: float(v.mean()) for j, v in loss.items()},
    }


def report(head):
    trial.verify.publication(
        [
            Path(__file__),
            Path(training.__file__),
            training.PATH,
            limit.REF,
            training.old.PATH,
            training.scope.PATH,
        ],
        head,
    )
    doc = b.fresh.read(training.PATH)
    old = b.fresh.read(training.old.PATH)
    assert doc["run"] == 1493 and doc["parent"] == training.LOCK == training.digest(old)
    assert (
        doc["ordinary"] == doc["off"] == 0
        and max(v["error"] for v in doc["hooks"]) <= 1e-5
    )
    data = b.fresh.read(training.scope.PATH)
    assert training.digest(data) == doc["inputs"] == training.old.LOCK
    assert (doc["first"], doc["actions"]) == training.decide(data, doc["signals"])
    previous = json.loads(limit.REF.read_bytes())
    assert previous["inputs"] == training.LOCK
    root = json.loads(training.h.limit.REF.read_bytes())
    _, arms, flags, acts = grade.inputs(root["publication"])
    _, _, y, phase, linked = grade.previous.load()
    np.testing.assert_array_equal(linked.ravel(), flags[:, 0])
    baseline = b.fresh.read(training.scope.plan.PATH)
    base, sides = map(np.array, (baseline["direct"], baseline["conditional"]))
    for j, a in (old["actions"] | doc["actions"]).items():
        m = acts[j] = np.array(a)
        if j in doc["first"]:
            branch = np.array(doc["first"][j])
            later = branch == 2
            np.testing.assert_array_equal(m[later], acts["off"][later])
            assert not m[~later, 0].any() and (m[~later, 1] == branch[~later]).all()
        forks = training.scope.plan.paths(base, sides, m)
        bit = flags[np.arange(256), m[:, 1]]
        arms[j] = np.where(bit[:, None], forks[..., 1], forks[..., 0])
        before = np.arange(64)[None, :] < m[:, 0, None]
        np.testing.assert_array_equal(arms[j][before], base[before])
    panels = {}
    counts = trial.grade.draws()
    for n, i in (("usual", 0), ("shifted", 8)):
        s = slice(i, i + 8)
        r = evaluate(
            {j: v.reshape(16, 16, 64)[s] for j, v in arms.items()},
            {j: v.reshape(16, 16, 2)[s] for j, v in acts.items()},
            flags.reshape(16, 16, 2)[s],
            y[s],
            phase[s],
            counts,
        )
        for prev in (previous, root):
            for j, v in prev["panels"][n]["brier"].items():
                assert abs(r["brier"][j] - v) <= 1e-12
        r["first"] = np.bincount(
            np.array(doc["first"][training.PRIMARY]).reshape(16, 16)[s].ravel(),
            minlength=3,
        ).tolist()
        panels[n] = r
    return {
        "run": 1494,
        "inputs": training.digest(doc),
        "publication": head,
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
        "aux": all(v["aux"] for v in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("publication")
    torch.set_num_threads(1)
    b.decoder.print_report(report(p.parse_args().publication))
