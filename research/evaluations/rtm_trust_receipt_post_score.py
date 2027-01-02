"""R1514. Compare the frozen post-check write to identical-observation controls."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_budget as budget
import rtm_trust_receipt_post as post
import torch

err = budget.err


def audit(doc, lock, encoder=post.encode, run=1513):
    assert post.digest(doc) == lock and doc["run"] == run and doc["ordinary"] == 0
    assert doc["revision"] == post.fit.fit.qwen.checkpoint.REVISION
    assert set(doc["learned"]) == set(post.READ)
    assert set(doc["signals"]) == set(post.READ | post.ABLATE)
    data = post.b.fresh.read(post.panel.DATA)
    assert post.digest(data) == doc["held"]
    x, a, info = encoder(post.panel.flatten(data["entries"]))
    assert post.digest(x.tolist()) == doc["x"] and doc["actions"] == a.tolist()
    for key, v in doc["learned"].items():
        assert np.asarray(v["matrix"]).shape == (8, 8)
        assert np.isfinite(v["matrix"]).all() and np.isfinite(v["trace"]).all()
        assert [row[0] for row in v["trace"]] == doc["train"]["order"]
        if key in post.fit.fit.KINDS:
            s = post.fit.fit.direct(key, x, torch.tensor(v["matrix"]))
            np.testing.assert_allclose(
                s.reshape(2, 256, 64).permute(1, 2, 0).numpy(),
                doc["signals"][key],
                rtol=0,
                atol=1e-6,
            )
    assert len(doc["hooks"]) == 2
    for side, check in enumerate(doc["hooks"]):
        assert len(set(check["sites"])) == 32 and check["error"] <= 1e-5
        np.testing.assert_allclose(
            np.asarray(doc["signals"]["rtm"]).reshape(-1, 2)[check["sites"], side],
            check["full"],
            rtol=0,
            atol=1e-5,
        )
    return a, info


def prepare(info, signals):
    all_s = signals | {"removed": np.zeros_like(signals["rtm"])}
    preds = {}
    for key, s in all_s.items():
        assert np.asarray(s).shape == tuple(info[-1].shape) and np.isfinite(s).all()
        v = (
            post.predict(info, torch.as_tensor(s, dtype=torch.double))
            .numpy()
            .transpose(0, 2, 1)
        )
        assert v.min() >= 0 and v.max() <= 1
        preds[key] = v
    return preds


def choose(raw, a, pred):
    np.testing.assert_array_equal(a, raw["policies"]["off"])
    p = raw["base"]
    side = a[:, 1]
    bit = raw["flags"][np.arange(len(a)), side].astype(int)
    arms = {}
    hashes = {}
    for k, v in pred.items():
        delivered = budget.order(p, v, bit)
        np.testing.assert_array_equal(delivered[:, 0], v[np.arange(len(p)), bit])
        np.testing.assert_array_equal(delivered[:, 1], v[np.arange(len(p)), 1 - bit])
        before = np.arange(p.shape[-1]) < a[:, 0, None]
        for branch in (0, 1):
            np.testing.assert_array_equal(delivered[:, branch][before], p[before])
        if k == "removed":
            for branch in (0, 1):
                prior = budget.adaptive.replay(raw, a, bit ^ branch)
                np.testing.assert_allclose(
                    delivered[:, branch], prior, rtol=0, atol=1e-14
                )
        hashes[k] = err.trial.digest(delivered.tolist())
        arms[k] = (((delivered - raw["labels"][:, None]) ** 2).mean(-1), side)
    base = ((p - raw["labels"]) ** 2).mean(-1)
    return arms, (np.column_stack((base, base)), side), hashes


def score(raw, doc, lock):
    a, info = audit(doc, lock)
    pred = prepare(info, doc["signals"])
    arms, none, hashes = choose(raw, a, pred)
    compare = budget.comparator()
    rows = {k: compare(v, none) for k, v in arms.items()}
    matched = {k: compare(arms["rtm"], v) for k, v in arms.items() if k != "rtm"}
    recommended = {k: budget.adaptive.recommend(v) for k, v in rows.items()}
    passed = {k: budget.adaptive.recommend(v) for k, v in matched.items()}
    return {
        "run": 1514,
        "basis": err.LOCK,
        "source": lock,
        "newTargets": 0,
        "vsNone": rows,
        "matched": matched,
        "recommend": recommended,
        "passed": passed,
        "support": recommended["rtm"] and all(passed.values()),
        "predictions": hashes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    parser.add_argument("lock")
    args = parser.parse_args()
    torch.set_num_threads(1)
    doc = post.b.fresh.read(post.PATH)
    err.trial.b.decoder.print_report(score(err.inputs(args.basis), doc, args.lock))
