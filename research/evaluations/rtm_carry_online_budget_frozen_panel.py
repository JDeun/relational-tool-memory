"""R4097–4100. Verify non-target observations and independent history IDs."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_online_budget_frozen_domains as domains
import rtm_carry_online_budget_replication_panel as earlier
import torch

b, prior, digest = earlier.b, earlier.prior, earlier.digest
LOCKS = (
    "29240fe85f17179b389f3179346f48450a3a07e23feb6a2c4f44c59d26622b1c",
    "3bff561a7a22e54bbd7544f6da2c6fa05bd8eb7d66bfc7847574bd2f94a9d227",
    "cd8f2cd0a9b4c8dcba9840023f5fd75d18df40f43d68daa0e051820db845c561",
    "5b6279cd127b4e2c763b6a04fdc94ced381cf8b25da425b933c23b85c2530018",
)
ROOT = earlier.ROOT


def panel(i):
    fresh = SimpleNamespace(
        VERSIONS=domains.versions(i),
        active=domains.active,
        provider=domains.provider,
        rep=domains.rep,
    )
    return SimpleNamespace(
        prior=prior,
        b=b,
        digest=digest,
        fresh=fresh,
        PATH=ROOT / f"rtm-autoresearch-{4097 + i}-observations.json.gz",
    )


include = earlier.include


def archive():
    past = earlier.archive()
    for i, lock in enumerate(LOCKS):
        path = earlier.panel(i).PATH
        assert b.decoder.sha256_file(path) == lock
        past = include(past, b.fresh.read(path))
    assert len(past) == 553216
    return past


def prepare(folder, wait):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h = prior.training_hazard()
    past = archive()
    for i in range(4):
        src = panel(i)
        saved = b.fresh.read(src.PATH) if src.PATH.exists() else None
        entries = []
        with patch.object(prior, "fresh", src.fresh):
            for j, v in enumerate(src.fresh.VERSIONS):
                if saved:
                    item = saved["entries"][j]
                    assert item["version"] == v
                else:
                    raw = folder / f"r{v}-unlabelled.json.gz"
                    end = monotonic() + wait
                    while not raw.exists() and monotonic() < end:
                        sleep(2)
                    assert raw.exists()
                    if wait:
                        sleep(1)
                    item = {"version": v, "data": b.fresh.read(raw)}
                entry = prior.checked(item, weights, h, folder)
                entries.append(entry)
                print(v, digest(entry), flush=True)
        ids = [a for entry in entries for a in prior.panel.attempts(entry)]
        doc = {
            "run": 4097 + i,
            "entries": entries,
            "ids": digest(sorted(ids)),
            "prior": digest(sorted(past)),
            "priorCount": len(past),
        }
        past = include(past, doc)
        if not saved:
            b.fresh.write(src.PATH, doc)
        assert digest(doc) == digest(b.fresh.read(src.PATH))
        print(src.PATH.name, b.decoder.sha256_file(src.PATH), len(past), flush=True)
    assert len(past) == 618752


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    prepare(args.folder, args.wait)
