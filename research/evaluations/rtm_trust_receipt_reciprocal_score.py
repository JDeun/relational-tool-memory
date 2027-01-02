"""R1518. Check joint ceilings and score the reciprocal read after freezing it."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_post_bound as bound
import rtm_trust_receipt_reciprocal as r
import torch

score = bound.score
budget = score.budget


def check(doc, lock):
    parent = r.b.fresh.read(r.post.PATH)
    a, info = score.audit(parent, r.LOCK)
    assert doc["run"] == 1517 and doc["parent"] == r.LOCK and r.digest(doc) == lock
    assert doc["revision"] == parent["revision"] and doc["ordinary"] == 0
    assert set(doc["learned"]) == set(r.TRAIN)
    assert set(doc["signals"]) == set(r.TRAIN + r.FROZEN)
    assert set(doc["checks"]) == {
        "first",
        "corrected",
        "removed",
        "withdraw",
        "restore",
    }
    assert max(doc["checks"].values()) <= 1e-6
    for obj in doc["learned"].values():
        assert np.asarray(obj["matrix"]).shape == (8, 8)
        assert np.isfinite(obj["trace"]).all() and np.isfinite(obj["matrix"]).all()
        assert [v[0] for v in obj["trace"]] == parent["train"]["order"]
    hx, _, _ = r.post.encode(r.audit.inputs())
    assert r.digest(hx.tolist()) == parent["x"]
    w = torch.tensor(doc["learned"]["direct"]["matrix"])
    u = (hx[:, [0, 2, 3, 7]] @ w[:4]).double().tanh()
    v = (hx[:, [1, 4, 5, 6]] @ w[4:]).double().tanh()
    calc = (u + v + 2 * u * v).sum(-1).reshape(2, 256, 64).permute(1, 2, 0) / 4
    np.testing.assert_allclose(
        calc.numpy(), doc["signals"]["direct"], atol=1e-6, rtol=0
    )
    sites = torch.maximum(
        info[1].diff(dim=2).abs().squeeze(-1).argmax(1), torch.tensor(a[:, 0])
    )
    actual = np.asarray(doc["signals"]["rtm"]).reshape(-1, 2)
    assert len(doc["hooks"]) == 2
    for side, test in enumerate(doc["hooks"]):
        assert test["sites"] == (torch.arange(0, 256, 8) * 64 + sites[::8]).tolist()
        np.testing.assert_allclose(
            actual[test["sites"], side], test["full"], atol=1e-5, rtol=0
        )
    return parent, a, info


def envelope(doc, info, pred):
    s = doc["signals"]
    total = np.asarray(s["rtm"])
    add = np.asarray(s["episode"]) + np.asarray(s["relation"])
    extra = score.prepare(info, {"rtm": add})["rtm"]
    result = {}
    for key, sl in (("usual", slice(128)), ("shifted", slice(128, 256))):
        result[key] = bound.bounds(
            {k: p[sl] for k, p in (pred | {"sum": extra}).items()}
        )
        result[key]["interactionRatio"] = float(
            np.linalg.norm(total[sl] - add[sl]) / np.linalg.norm(total[sl])
        )
    return result


def evaluate(doc, lock, path=None):
    parent, a, info = check(doc, lock)
    signals = doc["signals"] | {
        "original_" + k: v for k, v in parent["signals"].items()
    }
    pred = score.prepare(info, signals)
    caps = envelope(doc, info, pred)
    out = {
        "run": 1518,
        "parent": r.LOCK,
        "source": lock,
        "newTargets": 0,
        "ceilings": caps,
    }
    if path is None:
        return out
    raw = score.err.inputs(path)
    arms, none, hashes = score.choose(raw, a, pred)
    compare = budget.comparator()
    base = {k: compare(v, none) for k, v in arms.items()}
    matched = {k: compare(arms["rtm"], v) for k, v in arms.items() if k != "rtm"}
    for name, c in caps.items():
        for case in ("clean", "random", "worst1", "worst2"):
            g = {k: v[case][name]["gain"] for k, v in matched.items()}
            for k, val in g.items():
                assert val <= c["single"][k]
            j, k = c["pair"]
            weight = c["firstWeight"]
            assert weight * g[j] + (1 - weight) * g[k] <= c["upper"]
    passed = {k: budget.adaptive.recommend(v) for k, v in matched.items()}
    recommended = {k: budget.adaptive.recommend(v) for k, v in base.items()}
    return out | {
        "basis": score.err.LOCK,
        "vsNone": base,
        "matched": matched,
        "passed": passed,
        "recommend": recommended,
        "support": recommended["rtm"] and all(passed.values()),
        "predictions": hashes,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    parser.add_argument("--basis", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    doc = r.b.fresh.read(r.PATH)
    r.b.decoder.print_report(evaluate(doc, args.lock, args.basis))
