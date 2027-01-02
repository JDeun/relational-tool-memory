"""R1044–51. Fresh signed HTTP and MCP observation domains, no target execution."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from random import Random
from unittest.mock import patch

import rtm_recheck_transfer as previous
import torch

rep, b, trial = previous.rep, previous.b, previous.trial
provider = rep.trial
FAMILIES = dict(zip(range(1044, 1052), list(rep.families.values()) * 2, strict=True))
VERSIONS = tuple(FAMILIES)
BASE = provider.excursion


def excursion(v, namespace, g):
    start, stop, other = BASE(namespace, g)
    if v >= 1048 and provider.fixture.run == 795:
        rng = Random(f"{namespace}/time-shift/{g}")
        start = rng.choice((2, 38)) + rng.randint(0, 5)
        stop = start + rng.randint(5, 15)
    return start, stop, other


def fault(v, split, g):
    flip = int(trial.digest(["R1044", v, g]), 16) % 2
    return provider.fixture.run == 795 and provider.SPLITS.index(split) == flip


@contextmanager
def active(v):
    assert v in FAMILIES
    with (
        patch.object(rep, "families", FAMILIES),
        patch.object(rep, "__file__", __file__),
        rep.activate(v),
        patch.object(
            provider, "excursion", lambda namespace, g: excursion(v, namespace, g)
        ),
        patch.object(provider, "faulty_channel", lambda split, g: fault(v, split, g)),
    ):
        yield


def collect(folder, v):
    path = folder / f"r{v}-unlabelled.json.gz"
    assert not path.exists()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    with active(v):
        data = rep.base.study.collect(weights, {}, True)
    b.fresh.write(path, data)
    print(v, "observations", trial.digest(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cohort", type=int, choices=VERSIONS, required=True)
    parser.add_argument("--folder", type=Path)
    args, rest = parser.parse_known_args()
    torch.set_num_threads(1)
    if "--stdio" in rest:
        with active(args.cohort), patch.object(sys, "argv", [sys.argv[0], *rest]):
            rep.base.main()
    else:
        assert args.folder and not rest
        collect(args.folder, args.cohort)
