"""R1498. Score the frozen cross-slot experiment, including all prior development controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_delegate_score as earlier
import rtm_trust_receipt_joint_write as train
import torch

trial, grade, b = earlier.trial, earlier.grade, earlier.b
gate = train.gate
REF = trial.root / "rtm-autoresearch-1494-delegate.json"


def check(doc, previous, prior):
    assert (
        doc["run"] == 1497
        and doc["parent"] == train.LOCK == train.digest(previous) == prior["inputs"]
    )
    assert doc["initial"] == train.initial().tolist()
    assert doc["ordinary"] == 0 and doc["revision"] == previous["revision"]
    assert set(doc["learned"]) == set(train.TRAIN)
    for row in doc["learned"].values():
        assert (
            np.shape(row["trace"]) == (256, 2)
            and np.isfinite(row["trace"]).all()
            and row["trace"][0][1] > 0
        )
        assert np.shape(row["matrix"]) == (8, 8) and np.isfinite(row["matrix"]).all()
    assert (doc["first"], doc["actions"]) == train.decisions(doc["signals"])
    s = doc["signals"]
    np.testing.assert_allclose(
        s[train.PRIMARY],
        100 * (np.array(s["same_full"]) - np.array(s["same_sum"])),
        atol=1e-8,
        rtol=0,
    )
    assert len(doc["hooks"]) == 2
    for j, r in enumerate(doc["hooks"]):
        assert r["sites"] == list(range(j, 512, 16)) and 0 <= r["error"] <= 1e-5
        np.testing.assert_allclose(
            r["full"], np.ravel(s[train.PRIMARY])[r["sites"]], atol=1e-5, rtol=0
        )
    x, _ = train.old.unpack(b.fresh.read(gate.scope.PATH)["held"])
    for k in train.TRAIN[3:]:
        w = torch.tensor(doc["learned"][k]["matrix"])
        a = train.read(None, None, x, torch.arange(256), w, k)
        np.testing.assert_allclose(a.numpy(), s[k], atol=1e-6, rtol=0)


def evaluate(y, phase, flags, actions, pred, counts, prior):
    assert y.shape == phase.shape == (8, 16, 64) and flags.shape == (8, 16, 2)
    assert set(pred) == set(actions) | {"none", "both"} and len(pred) == 61
    assert np.isin(y, [0, 1]).all() and set(np.unique(phase)) == set(range(5))
    assert all(
        a.shape == y.shape and 0 <= a.min() <= a.max() <= 1 for a in pred.values()
    )
    k = train.PRIMARY
    losses = {j: (v - y) ** 2 for j, v in pred.items()}
    losses["coin"] = (losses["always_a"] + losses["always_b"]) / 2
    means = {n: float(v.mean()) for n, v in losses.items()}
    assert set(means) == set(prior["brier"]) | set(train.TRAIN + train.EXTRA)
    for j, v in prior["brier"].items():
        assert abs(means[j] - v) < 1e-12
    delta = {j: v - losses[k] for j, v in losses.items() if j != k}
    vs = {j: trial.grade.compare(d, counts) for j, d in delta.items()}
    changed = {}
    for j, a in actions.items():
        diff = (actions[k] != a).any(2)
        np.testing.assert_array_equal(pred[k][~diff], pred[j][~diff])
        changed[j] = int(diff.sum())
    u = flags[..., 0]
    masks = {
        "matched": u,
        "wrong": ~u,
        "ruleReturn": phase == 3,
        "channelReturn": phase == 4,
    }
    protection = {
        j: {n: float(delta[j][m].mean()) for n, m in masks.items()}
        for j in ("off", "scope_off", "always_a")
    }
    guard = (
        all(min(protection[j].values()) >= 0 for j in ("off", "scope_off"))
        and min(protection["always_a"][n] for n in ("matched", "wrong")) >= -0.0005
    )
    wins = {
        j: r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) > 0
        for j, r in vs.items()
    }
    return {
        "groups": protection,
        "brier": means,
        "different": changed,
        "vs": vs,
        "aux": wins["none"],
        "guard": guard,
        "pass": guard and all(v for j, v in wins.items() if j != "both"),
    }


def report(head):
    trial.verify.publication(
        [
            Path(__file__),
            Path(train.__file__),
            Path(gate.__file__),
            train.PATH,
            gate.PATH,
            train.old.PATH,
            gate.scope.PATH,
            REF,
        ],
        head,
    )
    doc = b.fresh.read(train.PATH)
    previous = b.fresh.read(gate.PATH)
    prior = json.loads(REF.read_bytes())
    check(doc, previous, prior)
    early = b.fresh.read(train.old.PATH)
    assert train.digest(early) == gate.LOCK
    baseline = b.fresh.read(gate.scope.plan.PATH)
    root = json.loads(gate.h.limit.REF.read_bytes())
    _, arms, flags, acts = grade.inputs(root["publication"])
    _, _, y, phase, linked = grade.previous.load()
    np.testing.assert_array_equal(linked.ravel(), flags[:, 0])
    base, sides = map(np.array, (baseline["direct"], baseline["conditional"]))
    for j, row in (early["actions"] | previous["actions"] | doc["actions"]).items():
        assert j not in arms
        a = acts[j] = np.array(row)
        if j in train.EXTRA[2:]:
            np.testing.assert_array_equal(a, acts["off"])
        if j in doc["first"]:
            f = np.array(doc["first"][j])
            later = f == 2
            np.testing.assert_array_equal(a[later], acts["off"][later])
            assert not a[~later, 0].any() and (a[~later, 1] == f[~later]).all()
        bit = flags[np.arange(256), a[:, 1]]
        forks = gate.scope.plan.paths(base, sides, a)
        arms[j] = np.where(bit[:, None], forks[..., 1], forks[..., 0])
        before = np.arange(64)[None, :] < a[:, 0, None]
        np.testing.assert_array_equal(arms[j][before], base[before])
    panels = {}
    counts = trial.grade.draws()
    for n, i in (("usual", 0), ("shifted", 8)):
        sl = slice(i, i + 8)
        panels[n] = evaluate(
            y[sl],
            phase[sl],
            flags.reshape(16, 16, 2)[sl],
            {k: v.reshape(16, 16, 2)[sl] for k, v in acts.items()},
            {k: v.reshape(16, 16, 64)[sl] for k, v in arms.items()},
            counts,
            prior["panels"][n],
        )
    return {
        "run": 1498,
        "publication": head,
        "inputs": train.digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(x["pass"] for x in panels.values()),
        "aux": all(x["aux"] for x in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("publication")
    torch.set_num_threads(1)
    b.decoder.print_report(report(p.parse_args().publication))
