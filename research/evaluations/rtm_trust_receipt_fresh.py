"""R1468–83. New domains for the frozen single-receipt test. No target collection."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_trust_unique_fresh as original
import torch

VERSIONS = tuple(range(1468, 1484))
FAMILIES = dict(zip(VERSIONS, original.FAMILIES.values(), strict=True))
provider = original.provider


@contextmanager
def registered():
    with (
        patch.object(original, "FAMILIES", FAMILIES),
        patch.object(original, "VERSIONS", VERSIONS),
        patch.object(original, "__file__", __file__),
    ):
        yield


@contextmanager
def active(v):
    assert v in VERSIONS
    with registered(), original.active(v):
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cohort", type=int, choices=VERSIONS, required=True)
    parser.add_argument("--folder", type=Path)
    args, rest = parser.parse_known_args()
    torch.set_num_threads(1)
    if "--stdio" in rest:
        with active(args.cohort), patch.object(sys, "argv", [sys.argv[0], *rest]):
            original.rep.base.main()
    else:
        assert args.folder and not rest
        with patch.object(original.old, "active", active):
            original.old.collect(args.folder, args.cohort)
