"""R5432–5435. Verify non-target observations and independent history IDs."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_online_budget_confirmation_domains as domains
import rtm_carry_online_budget_variance_panel as earlier
import torch

b, prior, digest = earlier.b, earlier.prior, earlier.digest
LOCKS = (
    "61220b544ebbc9a864af706def374ed9a6374aebfcca8493d7eafb99e559dc50",
    "3cb37dfcd6281cf8d6a8ff0a44939bf89647334fe49e2a3622d3623dd9e580f3",
    "9460e948ab8ab278a755f6f3a0174824cabec1e62cb601c5b9a03863928d82d0",
    "3cb46013b528b2be88a907104e49cce4aae0a9beed20878a121baf075ce8ebbf",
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
        PATH=ROOT / f"rtm-autoresearch-{5432 + i}-observations.json.gz",
    )


include = earlier.include


def archive():
    past = earlier.archive()
    for i, lock in enumerate(LOCKS):
        path = earlier.panel(i).PATH
        assert b.decoder.sha256_file(path) == lock
        past = include(past, b.fresh.read(path))
    assert len(past) == 880896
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
            "run": 5432 + i,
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
    assert len(past) == 946432


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    prepare(args.folder, args.wait)
