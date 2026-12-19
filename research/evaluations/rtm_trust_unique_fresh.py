"""R1381–96. Fresh cohorts with disjoint record donors and no target collection."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_age_fresh as old
import torch

FAMILIES = dict(zip(range(1381, 1397), list(old.FAMILIES.values()) * 2, strict=True))
VERSIONS = tuple(FAMILIES)
b, provider, rep = old.b, old.provider, old.rep


def fault(v, split, g):
    flip = int(old.trial.digest(["R1381", v, g]), 16) % 2
    return provider.fixture.run == 795 and provider.SPLITS.index(split) == flip


@contextmanager
def active(v):
    assert v in FAMILIES
    i = VERSIONS.index(v)
    schedule = old.VERSIONS[4 * (i // 8) + i % 4]
    with (
        patch.object(rep, "families", FAMILIES),
        patch.object(rep, "__file__", __file__),
        rep.activate(v),
        patch.object(
            provider,
            "excursion",
            lambda namespace, g: old.excursion(schedule, namespace, g),
        ),
        patch.object(provider, "faulty_channel", lambda split, g: fault(v, split, g)),
    ):
        yield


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
        with patch.object(old, "active", active):
            old.collect(args.folder, args.cohort)
