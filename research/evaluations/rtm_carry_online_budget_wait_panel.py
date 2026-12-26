"""R5089–5092. Verify non-target observations and independent history IDs."""

import argparse
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

import rtm_carry_online_budget_odds_panel as earlier
import rtm_carry_online_budget_wait_domains as domains
import torch

b, prior, digest = earlier.b, earlier.prior, earlier.digest
LOCKS = (
    "97a6e83130dd2142688b7a2bbacce240375eacdf53fb79a3a8cbddf73ccd7e78",
    "3833893181824b4acaa7e10fd076c95bfb29858871a4576bac43ce8f3a2caf8e",
    "48cf88dcb382c6a46e4c7a3c8d409c2e9825e18600901f770716d3f049c30057",
    "95f671185f5af1969bfd1c2ecfaec08c6ad6890dfe4528b53b3752d17fbcaffb",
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
        PATH=ROOT / f"rtm-autoresearch-{5089 + i}-observations.json.gz",
    )


include = earlier.include


def archive():
    past = earlier.archive()
    for i, lock in enumerate(LOCKS):
        path = earlier.panel(i).PATH
        assert b.decoder.sha256_file(path) == lock
        past = include(past, b.fresh.read(path))
    assert len(past) == 749824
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
            "run": 5089 + i,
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
    assert len(past) == 815360


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    prepare(args.folder, args.wait)
