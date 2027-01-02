"""R949–964. Replicate the trust intervention under new, matched cause assignments."""

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import rtm_causal_twins as twins
import torch

rep, b, trial, provider = twins.rep, twins.b, twins.trial, twins.provider
COHORTS = dict(zip(range(949, 965), list(rep.families.values()) * 4, strict=True))
VERSIONS = tuple(COHORTS)


@contextmanager
def active(v):
    block, lane = divmod(VERSIONS.index(v), 8)
    reverse, family = divmod(lane, 4)

    def domain(split):
        assert split in provider.SPLITS
        return f"rtm/{provider.fixture.run}/product-prospective/retention{block}{family}{split[-1]}"

    def fault(split, group):
        assert provider.fixture.run == 795
        flip = int(trial.digest(["R949", block, family, group]), 16) % 2
        return provider.SPLITS.index(split) == (flip ^ reverse)

    with (
        patch.object(rep, "families", COHORTS),
        patch.object(rep, "__file__", __file__),
        rep.activate(v),
        patch.object(rep.base.study, "RUNS", (795,)),
        patch.object(provider, "domain", domain),
        patch.object(provider, "faulty_channel", fault),
        patch.object(b.one, "pick", twins.pick),
    ):
        provider.select_fixture(795)
        yield


def identifiers(scopes):
    return [r["query"]["attempt"] for s in scopes for r in s["rows"]]


def collect(folder, v):
    path = folder / f"r{v}-unlabelled.json.gz"
    assert not path.exists()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    with active(v):
        scopes = b.one.collect_scopes(weights, survey_only=True)
        with provider.witnesses() as calls:
            logs = list(rep.base.study.regime.streams(weights, scopes, calls))
        assert len(scopes) == len(logs) == 16
        assert all(len(log[2]) == 8 for log in logs)
        ids = identifiers(scopes)
        assert len(ids) == len(set(ids)) == 1024
        data = {
            "groups": {"795": scopes},
            "attempts": trial.digest(ids),
            "novel": [log[3] for log in logs],
        }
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
