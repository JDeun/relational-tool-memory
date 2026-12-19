"""R1501. Replay the previous entire panel before measuring changes from conservative training."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_conservative as candidate
import rtm_trust_receipt_joint_write_score as prior
import torch

trial, b, joint, grade = prior.trial, prior.b, candidate.joint, prior.grade
gate = joint.gate
REF = trial.root / "rtm-autoresearch-1498-joint-write.json"


def verify(doc):
    assert (
        doc["run"] == 1500
        and doc["reference"] == candidate.LOCK
        and doc["parent"] == joint.LOCK
    )
    assert doc["costs"] == candidate.prepare()[-1]
    assert (
        set(doc["learned"]) == set(joint.TRAIN)
        and doc["initial"] == joint.initial().tolist()
    )
    assert (
        doc["revision"] == joint.fit.fit.qwen.checkpoint.REVISION
        and doc["ordinary"] == 0
    )
    for v in doc["learned"].values():
        assert np.shape(v["trace"]) == (256, 2) and np.isfinite(v["trace"]).all()
        assert np.shape(v["matrix"]) == (8, 8) and np.isfinite(v["matrix"]).all()
    signals = doc["signals"]
    assert (doc["first"], doc["actions"]) == joint.decisions(signals)
    np.testing.assert_allclose(
        signals[joint.PRIMARY],
        100 * (np.array(signals["same_full"]) - np.array(signals["same_sum"])),
        atol=1e-8,
        rtol=0,
    )
    assert len(doc["hooks"]) == 2
    for i, h in enumerate(doc["hooks"]):
        assert h["sites"] == list(range(i, 512, 16)) and 0 <= h["error"] <= 1e-5
        np.testing.assert_allclose(
            h["full"], np.ravel(signals[joint.PRIMARY])[h["sites"]], atol=1e-5, rtol=0
        )
    x, _ = joint.old.unpack(b.fresh.read(gate.scope.PATH)["held"])
    for k in joint.TRAIN[3:]:
        w = torch.tensor(doc["learned"][k]["matrix"])
        actual = joint.read(None, None, x, torch.arange(256), w, k)
        np.testing.assert_allclose(actual.numpy(), signals[k], atol=1e-6, rtol=0)


def panel(y, phase, flags, actions, pred, counts, base, original):
    names = set(joint.TRAIN + joint.EXTRA)

    def only(items, tag):
        return {
            k: v
            for k, v in items.items()
            if k not in names and not k.startswith("new_")
        } | {k: items[tag + k] for k in names}

    def run(tag):
        return prior.evaluate(
            y, phase, flags, only(actions, tag), only(pred, tag), counts, base
        )

    assert run("") == original
    row = run("new_")
    main = "new_" + joint.PRIMARY
    for k in names:
        actual = pred[main]
        same = (actions[k] == actions[main]).all(2)
        np.testing.assert_array_equal(pred[k][same], actual[same])
        label = "previous_" + k
        row["different"][label] = int((~same).sum())
        vs = trial.grade.compare((pred[k] - y) ** 2 - (actual - y) ** 2, counts)
        row["vs"][label] = vs
        row["brier"][label] = original["brier"][k]
        row["pass"] = (
            row["pass"]
            and vs["gain"] >= 0.0005
            and vs["bounds"][0] > 0
            and min(vs["families"]) > 0
        )
    return row


def run(head):
    trial.verify.publication(
        [
            candidate.PATH,
            Path(candidate.__file__),
            Path(__file__),
            Path(prior.__file__),
            Path(joint.__file__),
            joint.PATH,
            REF,
        ],
        head,
    )
    doc = b.fresh.read(candidate.PATH)
    verify(doc)
    ref = json.loads(REF.read_bytes())
    base = json.loads(prior.REF.read_bytes())
    full = b.fresh.read(joint.PATH)
    assert joint.digest(full) == ref["inputs"] == candidate.LOCK
    delegate = b.fresh.read(gate.PATH)
    prior.check(full, delegate, base)
    early = b.fresh.read(joint.old.PATH)
    assert joint.digest(early) == gate.LOCK
    root = json.loads(gate.h.limit.REF.read_bytes())
    _, arms, flags, acts = grade.inputs(root["publication"])
    _, _, y, phase, linked = grade.previous.load()
    np.testing.assert_array_equal(linked.ravel(), flags[:, 0])
    baseline = b.fresh.read(gate.scope.plan.PATH)
    direct, sides = map(np.array, (baseline["direct"], baseline["conditional"]))
    for entry, tag in ((early, ""), (delegate, ""), (full, ""), (doc, "new_")):
        for k, row in entry["actions"].items():
            key = tag + k
            assert key not in arms
            a = acts[key] = np.array(row)
            if "first" in entry:
                first = np.array(entry["first"][k])
                defer = first == 2
                np.testing.assert_array_equal(a[defer], acts["off"][defer])
                assert not a[~defer, 0].any() and (a[~defer, 1] == first[~defer]).all()
            bit = flags[np.arange(256), a[:, 1]]
            forks = gate.scope.plan.paths(direct, sides, a)
            arms[key] = np.where(bit[:, None], forks[..., 1], forks[..., 0])
            before = np.arange(64)[None, :] < a[:, 0, None]
            np.testing.assert_array_equal(arms[key][before], direct[before])
    panels = {}
    counts = trial.grade.draws()
    for n, i in (("usual", 0), ("shifted", 8)):
        sl = slice(i, i + 8)
        panels[n] = panel(
            y[sl],
            phase[sl],
            flags.reshape(16, 16, 2)[sl],
            {k: v.reshape(16, 16, 2)[sl] for k, v in acts.items()},
            {k: v.reshape(16, 16, 64)[sl] for k, v in arms.items()},
            counts,
            base["panels"][n],
            ref["panels"][n],
        )
    return {
        "run": 1501,
        "publication": head,
        "inputs": joint.digest(doc),
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": panels,
        "pass": all(r["pass"] for r in panels.values()),
        "aux": all(r["aux"] for r in panels.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("publication")
    torch.set_num_threads(1)
    b.decoder.print_report(run(p.parse_args().publication))
