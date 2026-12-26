"""R5400–5431. Four new-shift eight-cohort HTTP/MCP observation panels."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from random import Random
from unittest.mock import patch

import rtm_age_fresh as old
import torch

REG = "7d2c36b2abebf2032ed83b6327054b54c7736fa7"
FAMILIES = dict(zip(range(5400, 5432), list(old.FAMILIES.values()) * 4, strict=True))
VERSIONS = tuple(FAMILIES)
b, provider, rep = old.b, old.provider, old.rep


def versions(i):
    assert i in range(4)
    return VERSIONS[8 * i : 8 * i + 8]


def fault(v, split, g):
    flip = int(old.trial.digest(["R5400", v, g]), 16) % 2
    return provider.fixture.run == 795 and provider.SPLITS.index(split) == flip


def excursion(v, namespace, g):
    start, stop, other = old.BASE(namespace, g)
    if VERSIONS.index(v) % 8 >= 4 and provider.fixture.run == 795:
        rng = Random(f"{namespace}/confirmation/{v}/{g}")
        start = rng.choice((12, 37)) + rng.randrange(4)
        stop = start + rng.choice((2, 5, 10, 15))
    return start, stop, other


@contextmanager
def active(v):
    with (
        patch.object(rep, "families", FAMILIES),
        patch.object(rep, "__file__", __file__),
        rep.activate(v),
        patch.object(
            provider,
            "excursion",
            lambda namespace, g: excursion(v, namespace, g),
        ),
        patch.object(provider, "faulty_channel", lambda split, g: fault(v, split, g)),
    ):
        yield


def collect(folder, v):
    path = folder / f"r{v}-unlabelled.json.gz"
    if path.exists():
        print(v, "existing", old.trial.digest(b.fresh.read(path)), flush=True)
        return
    with patch.object(old, "active", active):
        old.collect(folder, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cohort", type=int, choices=VERSIONS)
    parser.add_argument("--folder", type=Path)
    args, rest = parser.parse_known_args()
    torch.set_num_threads(1)
    if "--stdio" in rest:
        assert args.cohort
        with active(args.cohort), patch.object(sys, "argv", [sys.argv[0], *rest]):
            rep.base.main()
    else:
        assert args.folder and not rest
        args.folder.mkdir(parents=True, exist_ok=True)
        for v in (args.cohort,) if args.cohort else VERSIONS:
            collect(args.folder, v)
