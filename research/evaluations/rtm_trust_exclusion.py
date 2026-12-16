"""R997. Switch the amount of discounting without changing the agreement signal."""

import argparse
import json

import numpy as np
import rtm_trust_consensus_score as prior
import torch

task = prior.task
PATH = task.root / "rtm-autoresearch-997-decisions.json.gz"
NAMES = ("residual", "median", "largest", "imitation", "internal")


def decisions(source):
    assert task.trial.digest(source) == prior.DIGEST
    preds = source["predictions"]
    base = np.asarray(preds["removed"])
    return {
        "run": 997,
        "inputs": prior.DIGEST,
        "actions": {
            k: (np.abs(np.asarray(preds[k]) - base) > 1e-12).tolist() for k in NAMES
        },
    }


def upper(base, off, y, mask):
    d = np.where(mask, off - base, 0)
    v = 2 * d * (y - base)
    w = d**2
    numerator = v.sum((1, 2))
    den = w.sum((1, 2))
    a = np.divide(numerator, 2 * den, out=np.zeros_like(numerator), where=den > 0).clip(
        0, 1
    )
    fixed = (a[:, None, None] * (v - a[:, None, None] * w)).mean((1, 2))
    oracle = np.maximum(0, v - w).mean((1, 2))
    assert (oracle >= fixed - 1e-12).all() and fixed.min() >= -1e-12
    return {"bestRate": a.tolist(), "fixed": fixed.tolist(), "oracle": oracle.tolist()}


def report():
    doc = task.b.fresh.read(PATH)
    archived = task.b.fresh.read(task.PATH)
    assert (
        task.trial.digest(doc)
        == "3acbb706ca355e6a352482e059341b026446a75155674ca471c937b1ab39f937"
    )
    assert doc == decisions(archived)
    preds = {k: np.asarray(v) for k, v in archived["predictions"].items()}
    base, off = preds["removed"], preds["excluded"]
    acts = {k: np.array(v) for k, v in doc["actions"].items()}
    old = json.loads((task.root / "rtm-autoresearch-996-consensus.json").read_bytes())
    direct = task.task.direct
    _, x, t, y, phase, novel = direct.load()
    np.testing.assert_array_equal(x[..., 1].sum(-1), base)
    assert np.isin(y, [0, 1]).all()
    for k, mask in acts.items():
        assert not mask[~t].any()
        assert mask.sum((1, 2)).tolist() == old["results"][k]["changes"]
        preds["switch-" + k] = np.where(mask, off, base)
    losses = {k: ((p - y) ** 2).mean((1, 2)) for k, p in preds.items()}
    rows = {}
    for k, mask in acts.items():
        name = "switch-" + k
        extra = {n: v for n, v in losses.items() if n != name}
        row = direct.compare(preds[name], base, y, t, phase, novel, extra)
        rows[k] = row | upper(base, off, y, mask)
    return {
        "run": 997,
        "heldTargets": y.size,
        "newTargets": 0,
        "decisions": task.trial.digest(doc),
        "results": rows,
        "pass": rows["residual"]["pass"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    if parser.parse_args().lock:
        assert not PATH.exists()
        source = task.b.fresh.read(task.PATH)
        doc = decisions(source)
        task.b.fresh.write(PATH, doc)
        print(task.trial.digest(doc))
    else:
        task.b.decoder.print_report(report())
