"""R932–935. Generate new pre-target observations, independent of the R922 weights."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_recheck_fresh_inputs as inputs
import torch

rep, b, trial = inputs.fresh.rep, inputs.b, inputs.trial
COHORTS = dict(zip(range(932, 936), rep.families.values(), strict=True))
VERSIONS = tuple(COHORTS)


@contextmanager
def active(v):
    with (
        patch.object(rep, "families", COHORTS),
        patch.object(rep, "__file__", __file__),
        rep.activate(v),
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


def build(folder, v):
    assert not (folder / f"r{v}-tree.json.gz").exists()
    with (
        patch.object(inputs, "fresh", sys.modules[__name__]),
        patch.object(inputs, "VERSIONS", VERSIONS),
    ):
        inputs.prepare(folder, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--cohort", type=int, choices=VERSIONS, required=True)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--build", action="store_true")
    args, rest = parser.parse_known_args()
    torch.set_num_threads(1)
    if "--stdio" in rest:
        with active(args.cohort), patch.object(sys, "argv", [sys.argv[0], *rest]):
            rep.base.main()
    else:
        assert args.folder and not rest
        if args.build:
            build(args.folder, args.cohort)
        else:
            collect(args.folder, args.cohort)
