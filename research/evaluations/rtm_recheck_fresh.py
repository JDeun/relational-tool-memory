"""R923–926. Signed local HTTP and MCP observations in new namespaces, without targets."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_pair_replication as rep
import torch

b = rep.protocol.b
COHORTS = dict(zip(range(923, 927), rep.families.values(), strict=True))


@contextmanager
def active(v):
    with (
        patch.object(rep, "families", COHORTS),
        patch.object(rep, "__file__", __file__),
        rep.activate(v),
    ):
        yield


def collect(v, folder):
    path = folder / f"r{v}-unlabelled.json.gz"
    assert not path.exists()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    with active(v):
        data = rep.base.study.collect(weights, {}, True)
    b.fresh.write(path, data)
    print(v, data["attempts"], rep.protocol.digest(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cohort", type=int, choices=tuple(COHORTS), required=True)
    parser.add_argument("--folder", type=Path)
    args, rest = parser.parse_known_args()
    torch.set_num_threads(1)
    if "--stdio" in rest:
        with active(args.cohort), patch.object(sys, "argv", [sys.argv[0], *rest]):
            rep.base.main()
    else:
        assert args.folder and not rest
        collect(args.cohort, args.folder)
