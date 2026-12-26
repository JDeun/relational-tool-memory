"""R1521. Compare a stored starting belief with the instantaneous and reciprocal writes."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_anchor as anchor
import rtm_trust_receipt_reciprocal_score as prev
import torch

post, score, budget = anchor.post, prev.score, prev.budget
PRIOR = "22f589441803d1c86f0545255aba27651637dd8596638d9b185f2de482e8815e"


def forecasts(lock):
    doc = post.b.fresh.read(anchor.PATH)
    assert doc["parent"] == anchor.previous.LOCK
    a, info = score.audit(doc, lock, encoder=anchor.encode, run=1520)
    previous = post.b.fresh.read(anchor.previous.PATH)
    original, old, ref = prev.check(previous, PRIOR)
    np.testing.assert_array_equal(a, old)
    for t, v in zip(info, ref, strict=True):
        torch.testing.assert_close(t, v, atol=0, rtol=0)
    signals = dict(doc["signals"])
    signals.update({"original_" + k: s for k, s in original["signals"].items()})
    signals.update({"reciprocal_" + k: s for k, s in previous["signals"].items()})
    pred = score.prepare(info, signals)
    return a, pred, prev.envelope(doc, info, pred)


def run(lock, path):
    a, pred, caps = forecasts(lock)
    out = {
        "run": 1521,
        "source": lock,
        "prior": PRIOR,
        "newTargets": 0,
        "ceilings": caps,
    }
    if path is None:
        return out
    raw = score.err.inputs(path)
    arms, none, hashes = score.choose(raw, a, pred)
    compare = budget.comparator()
    groups = {}
    for name, val in hashes.items():
        groups.setdefault(val, []).append(name)
    names = [v[0] for v in groups.values()]
    assert "rtm" in names
    rows = {k: compare(arms[k], none) for k in names}
    matched = {k: compare(arms["rtm"], arms[k]) for k in names if k != "rtm"}
    for label, c in caps.items():
        for case in ("clean", "random", "worst1", "worst2"):
            gain = {k: v[case][label]["gain"] for k, v in matched.items()}
            gain["rtm"] = 0.0
            for nameset in groups.values():
                for k in nameset[1:]:
                    gain[k] = gain[nameset[0]]
            assert all(gain[k] <= u for k, u in c["single"].items() if k != "sum")
            i, j = c["pair"]
            w = c["firstWeight"]
            assert w * gain[i] + (1 - w) * gain[j] <= c["upper"]
    passed = {k: budget.adaptive.recommend(v) for k, v in matched.items()}
    recommended = {k: budget.adaptive.recommend(v) for k, v in rows.items()}
    return out | {
        "basis": score.err.LOCK,
        "vsNone": rows,
        "matched": matched,
        "predictions": hashes,
        "duplicates": [g for g in groups.values() if len(g) > 1],
        "passed": passed,
        "recommend": recommended,
        "support": recommended["rtm"]
        and all(passed.values())
        and len(groups[hashes["rtm"]]) == 1,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lock")
    parser.add_argument("--basis", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.checkpoint:
        assert args.basis is None
        torch.set_num_threads(4)
        result = anchor.audit.rewrite(
            args.checkpoint,
            anchor.audit.inputs(),
            args.lock,
            encoder=anchor.encode,
            source=anchor.PATH,
        )
    else:
        result = run(args.lock, args.basis)
    post.b.decoder.print_report(result)
