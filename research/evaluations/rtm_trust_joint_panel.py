"""R1324–31. Bind fresh histories and model inputs, with no outcome acquisition."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_joint_fresh as fresh
import rtm_trust_panel as earlier
import rtm_trust_transfer as previous
import torch

panel = earlier.panel
VERSIONS = fresh.VERSIONS
b, root, digest = panel.b, panel.root, panel.digest
PATH = root / "rtm-autoresearch-1324-observations.json.gz"
HELD = root / "rtm-autoresearch-1324-held.json.gz"


def history():
    prior = earlier.history()
    old = b.fresh.read(earlier.PATH)
    held = b.fresh.read(earlier.HELD)
    assert digest(held) == previous.DIGEST and held["observations"] == digest(old)
    assert digest(sorted(prior)) == old["prior"] and len(prior) == 143616
    ids = [x for e in old["entries"] for x in panel.attempts(e)]
    assert old["ids"] == digest(sorted(ids))
    assert len(set(ids)) == len(ids) == 16384 and prior.isdisjoint(ids)
    return prior.union(ids)


def make(folder, v):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h, _ = panel.source.learn()
    data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
    with patch.object(panel, "fresh", fresh), patch.object(panel, "VERSIONS", VERSIONS):
        entry = panel.prepare(v, data, weights, h)
    assert entry["version"] == v and len(panel.attempts(entry)) == 2048
    return entry


def gather(folder):
    earlier_ids = history()
    assert len(earlier_ids) == 160000
    entries = [b.fresh.read(folder / f"r{v}-predicted.json.gz") for v in VERSIONS]
    assert tuple(e["version"] for e in entries) == VERSIONS
    ids = [x for e in entries for x in panel.attempts(e)]
    assert len(ids) == len(set(ids)) == 16384 and earlier_ids.isdisjoint(ids)
    for e in entries:
        assert len(e["predictions"]) == 17 and np.array(e["matched"]).reshape(
            2, 16
        ).sum(1).tolist() == [8, 8]
        assert e["data"] == b.fresh.read(folder / f"r{e['version']}-unlabelled.json.gz")
    train = b.fresh.read(panel.fixed.direct.data.PATH)
    assert digest(train) == panel.fixed.direct.SOURCE
    doc = {
        "run": 1324,
        "entries": entries,
        "prior": digest(sorted(earlier_ids)),
        "ids": digest(sorted(ids)),
        "training": panel.fixed.direct.SOURCE,
        "direct": panel.fixed.FROZEN,
    }
    x = np.stack([e["x"] for e in entries])
    assert x.shape == (8, 32, 64, 16)
    held = {
        "run": 1324,
        "observations": digest(doc),
        "held": {"x": x.reshape(-1, 64, 16).tolist()},
        "bridges": train["bridges"],
    }
    return doc, held


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cohort", type=int, choices=VERSIONS)
    args = parser.parse_args()
    if args.cohort:
        doc = make(args.folder, args.cohort)
        path = args.folder / f"r{args.cohort}-predicted.json.gz"
        if not path.exists():
            b.fresh.write(path, doc)
        assert b.fresh.read(path) == doc
        print(args.cohort, digest(doc))
    else:
        doc, held = gather(args.folder)
        for p, x in ((PATH, doc), (HELD, held)):
            if not p.exists():
                b.fresh.write(p, x)
            assert b.fresh.read(p) == x
        print(digest(doc), digest(held), doc["ids"])
