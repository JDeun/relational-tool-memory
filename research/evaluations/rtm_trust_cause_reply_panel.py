"""R1724. Validate signed observations and replay both latest-response scenarios."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_reply_fresh as fresh
import rtm_trust_cause_reply_pairs as pairs
import torch

timing, panel = pairs.timing, pairs.panel
root, b, digest = timing.root, timing.b, timing.digest
VERSIONS = fresh.VERSIONS
OBS = root / "rtm-autoresearch-1724-observations.json.gz"
PATH = root / "rtm-autoresearch-1724-pairs.npz"


def one(v, data, h, weights):
    i = VERSIONS.index(v)
    with patch.object(panel, "fresh", fresh), patch.object(panel, "VERSIONS", VERSIONS):
        item = panel.prepare(v, data, weights, h)
    item = {k: item[k] for k in ("version", "data", "matched", "predictions")}
    records = []
    select = panel.source.plan.select
    with fresh.active(v):
        rows = select.initial_states(weights, item, i, item["matched"], 2)
        ref = np.asarray(item["predictions"]["age_both"])
        for j, (initial, obs, ledger) in enumerate(rows):
            m = select.state(initial)
            args = (
                (m.fixed + m.waiting).numpy(),
                m.entry.sum(0)[0].numpy(),
                [(a.numpy(), c.numpy(), p, r) for a, c, p, r in obs],
                m.error,
            )
            records.append(pairs.replay(args, ledger, h[3:4], ref[j]))
    assert len(records) == 32 and len(panel.attempts(item)) == 2048
    latest, z, w = map(np.stack, zip(*records, strict=True))
    return item, {
        "raw": np.array(digest(data)),
        "latest": latest,
        "joint": z,
        "weight": w,
    }


def part(folder, v):
    return folder / f"r{v}-replay.npz"


def work(folder, versions):
    h, key = panel.source.learn()
    assert key == b.fresh.read(panel.fixed.direct.data.PATH)["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    for v in versions:
        raw = folder / f"r{v}-unlabelled.json.gz"
        file = folder / f"r{v}-checked.json.gz"
        if part(folder, v).exists() and file.exists():
            with np.load(part(folder, v), allow_pickle=False) as f:
                assert (
                    str(f["raw"])
                    == digest(b.fresh.read(raw))
                    == digest(b.fresh.read(file)["data"])
                )
            continue
        item, doc = one(v, b.fresh.read(raw), h, weights)
        if not file.exists():
            b.fresh.write(file, item)
        assert digest(item) == digest(b.fresh.read(file))
        pairs.base.save(doc, part(folder, v))
        print(v, digest(item), flush=True)


def consolidated(folder):
    previous = timing.panel.history()
    old = b.fresh.read(timing.panel.PATH)
    earlier = {a for it in old["entries"] for a in panel.attempts(it)}
    assert len(earlier) == 16384 and digest(sorted(earlier)) == old["ids"]
    assert previous.isdisjoint(earlier) and digest(sorted(previous)) == old["prior"]
    previous.update(earlier)
    items = []
    arrays = {k: [] for k in ("latest", "joint", "weight")}
    for v in VERSIONS:
        item = b.fresh.read(folder / f"r{v}-checked.json.gz")
        assert item["version"] == v
        with np.load(part(folder, v), allow_pickle=False) as f:
            assert str(f["raw"]) == digest(item["data"])
            for k, seq in arrays.items():
                seq.append(f[k])
        items.append(item)
    ids = [a for it in items for a in panel.attempts(it)]
    assert len(ids) == len(set(ids)) == 16384 and previous.isdisjoint(ids)
    doc = {
        "run": 1724,
        "entries": items,
        "ids": digest(sorted(ids)),
        "prior": digest(sorted(previous)),
        "priorCount": len(previous),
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
    pairs.base.save(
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
        assert not args.cohort
        for item in b.fresh.read(OBS)["entries"]:
            raw = args.folder / f"r{item['version']}-unlabelled.json.gz"
            if not raw.exists():
                b.fresh.write(raw, item["data"])
    work(args.folder, (args.cohort,) if args.cohort else VERSIONS)
    if not args.cohort:
        consolidated(args.folder)
