"""R4509–4512. Verify non-target observations and independent history IDs."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_online_budget_frozen_panel as earlier
import rtm_carry_online_budget_short_domains as domains
import torch

b, prior, digest = earlier.b, earlier.prior, earlier.digest
LOCKS = (
    "803f8b7fe580408fc4ef147ac82ac4f94a41d8fe92611c14baa0391cf69ba3da",
    "6895a7e638cd8d298fb93e77f95c9f048b2bde9c1f30e1555cb3f9b2e12a0c21",
    "94fcf0cd66ac8c44debda3972b4025149928d7e4619b5be5ad9203d0d1c527f3",
    "8caf43aa0fb9129faac2ed086e070884a866ab4eb38dcff420e797b9e7767fac",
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
        PATH=ROOT / f"rtm-autoresearch-{4509 + i}-observations.json.gz",
    )


include = earlier.include


def archive():
    past = earlier.archive()
    for i, lock in enumerate(LOCKS):
        path = earlier.panel(i).PATH
        assert b.decoder.sha256_file(path) == lock
        past = include(past, b.fresh.read(path))
    assert len(past) == 618752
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
            "run": 4509 + i,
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
    assert len(past) == 684288


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    prepare(args.folder, args.wait)
