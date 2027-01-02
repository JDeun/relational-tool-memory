"""R820–821. Collect signed evidence before executing any target."""

import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import rtm_notice_prospective as study
import rtm_pair_compatibility as task
import torch

from rtm_model.revision_evidence import digest

pair = task.pair
b, trial = study.b, study.trial
RUNS = (820, 821)
SPLITS = ("pair820a", "pair820b")


@contextmanager
def witnesses(outcome_seal=None):
    args = ("--fixture", str(trial.fixture.run))
    if outcome_seal is not None:
        args += ("--outcome-seal", outcome_seal)
    with (
        trial.persistent_http_tool(
            publication=trial.product.PUBLICATION,
            endpoint=trial.product.PATH,
            provider=partial(trial.provider, "openapi", outcome_seal=outcome_seal),
        ) as http,
        trial.grouped.mcp_tool(__file__, arguments=args, structured=True) as mcp,
    ):
        yield {"openapi": http, "mcp": mcp}


@contextmanager
def fresh_domains():
    # Keep the original provider versions for their intervention rules.
    # The new namespace changes request identifiers, policy draws and receipt keys.
    old = trial.SPLITS, trial.FIXTURES, trial.witnesses, trial.fixture
    trial.SPLITS = SPLITS
    trial.FIXTURES = trial.FIXTURES | {
        795: trial.Fixture(
            795,
            trial.READOUT_TOOLS,
            {"openapi": ("content", "parse_code"), "mcp": ("document", "rule_key")},
            trial.readout_parse,
        ),
        796: trial.Fixture(
            796,
            trial.READOUT_TOOLS,
            {"openapi": ("request", "read_code"), "mcp": ("element", "case_number")},
            trial.readout_parse,
        ),
    }
    trial.witnesses = witnesses
    try:
        yield
    finally:
        trial.SPLITS, trial.FIXTURES, trial.witnesses, trial.fixture = old


def build(weights, groups):
    traces, compatibility = [], []
    for v in study.RUNS:
        trial.select_fixture(v)
        scopes = groups[str(v)]
        records = {
            (s["split"], s["group"]): trial.calibration_masks(
                s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
            )
            for s in scopes
        }
        for s in scopes:
            t, c = pair.group(study.regime.ret, weights, s, records)
            traces.append(t)
            compatibility.append(c)
    p, z = np.stack(traces)[:, pair.INDEX].transpose(3, 0, 1, 4, 2)
    x = task.encode(p[:, :, :16], z[:, :, :16], np.array(compatibility))
    swapped = x.reshape(32, 4, 16, 2, 4, 2)[..., [0, 2, 1, 3], :].reshape(x.shape)
    return np.stack([x, swapped])


def rows(x):
    assert x.shape == (2, 32, 4, 16, 16)
    return [[0, v, 0.5] for v in x.reshape(-1, 16).tolist()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", type=int, choices=study.RUNS)
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--outcome-seal")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stdio:
        trial.select_fixture(args.fixture)
        trial.grouped.stdio(
            partial(trial.provider, "mcp", outcome_seal=args.outcome_seal),
            name="Pair parser witness",
            structured=True,
            payload_model=trial.product.Envelope,
        )
        return
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    data = study.collect(weights, {}, True)
    inputs = rows(build(weights, data["groups"]))
    b.fresh.write(args.output, data)
    b.fresh.write(args.inputs, {"rows": inputs})
    print(data["attempts"], len(inputs), digest(inputs))


if __name__ == "__main__":
    with fresh_domains():
        main()
