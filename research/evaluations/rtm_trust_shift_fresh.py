"""R1412–1443. New paired calibration and target contexts, no target execution."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_age_fresh as old
import torch

VERSIONS = tuple(range(1412, 1444))
FAMILIES = {
    v: old.FAMILIES[1044 + (v - 1412) // 16 * 4 + (v - 1412) % 4] for v in VERSIONS
}
b, provider, rep = old.b, old.provider, old.rep


def fault(v, split, g):
    flip = int(old.trial.digest(["R1412", "fault", v, g]), 16) % 2
    return provider.fixture.run == 795 and provider.SPLITS.index(split) == flip


@contextmanager
def active(v):
    assert v in FAMILIES
    schedule = 1044 + (v - 1412) // 16 * 4 + (v - 1412) % 4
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
