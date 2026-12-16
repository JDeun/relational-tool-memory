"""R932–935. Verify pre-target IDs and commit all direct controls before the model reads."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_recheck_split as split
import rtm_recheck_transfer as transfer
import torch

early, r, p, b = split.early, split.r, split.p, split.b
old, learn, trial = r.fresh, r.learn, r.trial
ROOT = r.ROOT
PATH = ROOT / "rtm-autoresearch-932-observations.json.gz"
VERSIONS = transfer.VERSIONS


def historical():
    ids = old.inputs.historical()
    data, doc = old.published()
    assert (
        doc["commitment"]
        == "0a24d4177fbd2798c7095cf2847b2222892f59922bdc1bf31007f8345066180d"
    )
    for v in old.inputs.VERSIONS:
        item = data["entries"][str(v)]
        with old.fresh.active(v):
            _, attempts = old.audit.phases(item["data"])
        assert trial.digest(attempts) == item["data"]["attempts"]
        ids.update(attempts)
    assert len(ids) == 53504
    return ids


def rows(entries):
    return [s for v in VERSIONS for s in entries[str(v)]["cells"]]


def verify(entries):
    ids = []
    assert set(entries) == set(map(str, VERSIONS))
    for i, v in enumerate(VERSIONS):
        item = entries[str(v)]
        assert item["version"] == v and len(item["cells"]) == 32
        with transfer.active(v):
            _, _, t = old.audit.assignment(i, item)
            np.testing.assert_array_equal(t, item["matched"])
            _, attempts = old.audit.phases(item["data"])
        assert trial.digest(attempts) == item["data"]["attempts"]
        ids.extend(attempts)
    assert len(set(ids)) == len(ids) == 8192 and historical().isdisjoint(ids)
    return trial.digest(sorted(ids))


def frozen(path, report, field):
    doc = b.fresh.read(path)
    assert (
        trial.digest(doc)
        == json.loads((ROOT / f"rtm-autoresearch-{report}.json").read_bytes())[field]
    )
    return doc


def controls(cells):
    ref = old.inputs.choices(cells)
    x = np.asarray([s["x"] for s in cells])
    prices = {
        k: np.array(v)
        for k, v in b.fresh.read(learn.LOCK)["training"]["prices"].items()
    }
    lock = frozen(r.LOCK, "927-robust", "lock")
    low, _, high = r.gains(x)
    for k, v in zip(r.NAMES, (low, high, np.minimum(low, high)), strict=True):
        price = np.array(lock["prices"][k])
        margin = v - np.array([price[j, 2 if i == -1 else 1] for i, j in p.NODES])
        ref[k] = p.rank(margin).tolist()
    rate = frozen(early.LOCK, "930-early", "lock")["training"]["rate"]
    rates = frozen(split.LOCK, "931-split", "lock")["training"]["rates"]
    q = early.ratios(x, prices["value"])
    ref["early"] = p.rank(q - rate).tolist()
    ref["split"] = split.choose(q, rates).tolist()
    assert len(ref) == 14 and all(
        len(v) == 128 and np.isin(v, np.arange(28)).all() for v in ref.values()
    )
    held = learn.encode(x[:, learn.ACTIVE])
    margin = p.margins(x, prices)["value"][:, learn.ACTIVE]
    np.testing.assert_array_equal(
        learn.expand(x, prices, np.zeros_like(margin)), ref["value"]
    )
    return ref, {"x": held.tolist(), "margin": margin.tolist()}


def prepare(folder):
    assert not PATH.exists()
    entries = {}
    for v in VERSIONS:
        item = b.fresh.read(folder / f"r{v}-tree.json.gz")
        assert item["data"] == b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        entries[str(v)] = item
    key = verify(entries)
    ref, held = controls(rows(entries))
    doc = {
        "runs": list(VERSIONS),
        "priorUnique": 53504,
        "attemptDigest": key,
        "entries": entries,
        "controls": ref,
        "held": trial.digest(held),
    }
    b.fresh.write(PATH, doc)
    print(trial.digest(doc), key, trial.digest(held), flush=True)


def read():
    doc = b.fresh.read(PATH)
    assert doc["runs"] == list(VERSIONS) and doc["priorUnique"] == 53504
    assert doc["attemptDigest"] == verify(doc["entries"])
    ref, held = controls(rows(doc["entries"]))
    assert ref == doc["controls"] and trial.digest(held) == doc["held"]
    return doc, held


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    torch.set_num_threads(1)
    args = parser.parse_args()
    if args.folder:
        prepare(args.folder)
    else:
        doc, held = read()
        print(trial.digest(doc), doc["attemptDigest"], trial.digest(held))
