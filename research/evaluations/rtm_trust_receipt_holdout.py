"""R1809. Validate the new panel and reproduce paired replies without outcomes."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_reply_panel as prev
import rtm_trust_cause_stop_panel as prior_panel
import rtm_trust_receipt_domains as fresh
import torch

root, b, digest = prev.root, prev.b, prev.digest
VERSIONS = fresh.VERSIONS
OBS = root / "rtm-autoresearch-1809-observations.json.gz"
PATH = root / "rtm-autoresearch-1809-pairs.npz"


def work(folder, versions):
    with patch.object(prev, "fresh", fresh), patch.object(prev, "VERSIONS", VERSIONS):
        prev.work(folder, versions)


def history():
    prior = prior_panel.history()
    older = b.fresh.read(prior_panel.OBS)
    ids = [a for it in older["entries"] for a in prev.panel.attempts(it)]
    assert len(set(ids)) == len(ids) == 16384 and prior.isdisjoint(ids)
    assert (
        digest(sorted(ids)) == older["ids"] and digest(sorted(prior)) == older["prior"]
    )
    return prior.union(ids)


def consolidated(folder):
    prior = history()
    items = []
    arrays = {k: [] for k in ("latest", "joint", "weight")}
    for v in VERSIONS:
        item = b.fresh.read(folder / f"r{v}-checked.json.gz")
        assert item["version"] == v
        with np.load(prev.part(folder, v), allow_pickle=False) as f:
            assert str(f["raw"]) == digest(item["data"])
            for k, seq in arrays.items():
                seq.append(f[k])
        items.append(item)
    ids = [a for it in items for a in prev.panel.attempts(it)]
    assert len(ids) == len(set(ids)) == 16384 and prior.isdisjoint(ids)
    doc = {
        "run": 1809,
        "entries": items,
        "ids": digest(sorted(ids)),
        "prior": digest(sorted(prior)),
        "priorCount": len(prior),
    }
    if not OBS.exists():
        b.fresh.write(OBS, doc)
    assert digest(b.fresh.read(OBS)) == digest(doc)
    z = np.concatenate(arrays["joint"]).swapaxes(0, 1)
    w = np.concatenate(arrays["weight"]).swapaxes(0, 1)
    latest = np.concatenate(arrays["latest"])
    assert z.shape == (3, 256, 64, 4, 2) and w.shape == (2, 256, 64)
    np.testing.assert_allclose(
        w.sum(0), (latest >= 0).astype(float), atol=1e-10, rtol=0
    )
    prev.pairs.base.save(
        {"joint": z, "weight": w, "latest": latest, "source": np.array(digest(doc))},
        PATH,
    )
    print(digest(doc), doc["ids"], doc["priorCount"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cohort", type=int, choices=VERSIONS)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replay:
        args.folder.mkdir(parents=True, exist_ok=True)
        for item in b.fresh.read(OBS)["entries"]:
            raw = args.folder / f"r{item['version']}-unlabelled.json.gz"
            if not raw.exists():
                b.fresh.write(raw, item["data"])
    work(args.folder, (args.cohort,) if args.cohort else VERSIONS)
    if not args.cohort:
        consolidated(args.folder)
