"""R1950. Collect non-target timing observations and check historical disjointness."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch

import rtm_carry_delivery_panel as prior
import rtm_carry_delivery_timing_domains as fresh
import torch

b, digest = prior.b, prior.digest
PATH = prior.PATH.with_name("rtm-autoresearch-1950-observations.json.gz")
LOCK = "cecab66ceca2e9318facb181207d2d01f01dee9e31cd6129ca3932a8caf27387"


def archive():
    history = prior.archive()
    assert b.decoder.sha256_file(prior.PATH) == LOCK
    previous = b.fresh.read(prior.PATH)
    ids = [a for item in previous["entries"] for a in prior.panel.attempts(item)]
    assert len(history) == 192768 and previous["prior"] == digest(sorted(history))
    assert len(ids) == len(set(ids)) == 16384 and history.isdisjoint(ids)
    assert digest(sorted(ids)) == previous["ids"]
    return history.union(ids)


def prepare(folder, wait):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h = prior.training_hazard()
    saved = b.fresh.read(PATH) if PATH.exists() else None
    entries = []
    with patch.object(prior, "fresh", fresh):
        for i, v in enumerate(fresh.VERSIONS):
            if saved:
                item = saved["entries"][i]
                assert item["version"] == v
            else:
                raw = folder / f"r{v}-unlabelled.json.gz"
                end = monotonic() + wait
                while not raw.exists() and monotonic() < end:
                    sleep(2)
                if wait:
                    sleep(1)
                item = {"version": v, "data": b.fresh.read(raw)}
            entry = prior.checked(item, weights, h, folder)
            entries.append(entry)
            count = sum(c["branch"] != 0 for row in entry["checks"] for c in row)
            print(v, count, digest(entry), flush=True)
    earlier = archive()
    ids = [a for item in entries for a in prior.panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 16384 and earlier.isdisjoint(ids)
    doc = {
        "run": 1950,
        "entries": entries,
        "ids": digest(sorted(ids)),
        "prior": digest(sorted(earlier)),
        "priorCount": len(earlier),
    }
    if not saved:
        b.fresh.write(PATH, doc)
    assert digest(doc) == digest(b.fresh.read(PATH))
    print(b.decoder.sha256_file(PATH), doc["ids"], len(earlier))


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    assert PATH.exists() or args.folder is not None
    prepare(args.folder, args.wait)
