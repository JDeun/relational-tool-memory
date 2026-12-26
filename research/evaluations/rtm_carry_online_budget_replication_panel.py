"""R3641–3644. Verify non-target observations and independent history IDs."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_online_budget_fresh as earlier
import rtm_carry_online_budget_replication as domains
import torch

b, prior, digest = earlier.b, earlier.prior, earlier.digest
LOCK = "9ac6eb3337ddd4b997c99280fc7c36d31136defc734c50d1b7ea5da448bd206a"
ROOT = earlier.PATH.parent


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
        PATH=ROOT / f"rtm-autoresearch-{3641 + i}-observations.json.gz",
    )


def include(history, doc):
    ids = [a for item in doc["entries"] for a in prior.panel.attempts(item)]
    assert len(ids) == len(set(ids)) == 16384 and history.isdisjoint(ids)
    assert doc["prior"] == digest(sorted(history)) and doc["priorCount"] == len(history)
    assert doc["ids"] == digest(sorted(ids))
    return history.union(ids)


def archive():
    assert b.decoder.sha256_file(earlier.PATH) == LOCK
    past = include(earlier.archive(), b.fresh.read(earlier.PATH))
    assert len(past) == 487680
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
            "run": 3641 + i,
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
    assert len(past) == 553216


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    prepare(args.folder, args.wait)
