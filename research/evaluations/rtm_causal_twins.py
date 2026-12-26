"""R937–944. Matched signed scopes that differ only in the intervention on execution."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_recheck_fresh_inputs as inputs
import torch

rep, b, trial = inputs.fresh.rep, inputs.b, inputs.trial
COHORTS = dict(zip(range(937, 945), list(rep.families.values()) * 2, strict=True))
VERSIONS = tuple(COHORTS)


provider = rep.trial


def family(v):
    return VERSIONS.index(v) % 4


def fault(v, split, group):
    assignment = int(trial.digest(["R937", family(v), group]), 16) % 2
    return provider.fixture.run == 795 and provider.SPLITS.index(split) == (
        assignment ^ int(v >= 941)
    )


def pick(states, route, target, instance):
    # Scope identifiers differ between twins and must not influence inspection.
    return min(
        (i for i in range(4) if i != target),
        key=lambda i: (
            bool(states[route][0] & (1 << i)),
            trial.digest([states, route, target, i]),
        ),
    )


@contextmanager
def active(v):
    def domain(split):
        assert split in provider.SPLITS
        return (
            f"rtm/{provider.fixture.run}/product-prospective/twin{family(v)}{split[-1]}"
        )

    with (
        patch.object(rep, "families", COHORTS),
        patch.object(rep, "__file__", __file__),
        rep.activate(v),
        patch.object(provider, "domain", domain),
        patch.object(provider, "faulty_channel", lambda split, g: fault(v, split, g)),
        patch.object(b.one, "pick", pick),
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
