"""R827–830. Same fitted receipt policy and provider families, new signed domains."""

import argparse
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import rtm_pair_probe_trial as protocol

base, trial = protocol.probe, protocol.check.trial
families = {
    827: protocol.fit.pair.direction.policy.run,
    828: protocol.fit.pair.direction.test,
    829: base.pilot,
    830: base,
}


@contextmanager
def witnesses(cohort, outcome_seal=None):
    args = ("--cohort", str(cohort), "--fixture", str(trial.fixture.run))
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
def domains(cohort):
    with families[cohort].fresh_domains():
        trial.SPLITS = tuple(f"repeat{cohort}{letter}" for letter in "ab")
        trial.witnesses = partial(witnesses, cohort)
        yield


@contextmanager
def activate(cohort):
    config = SimpleNamespace(
        __file__=__file__,
        study=base.study,
        pilot=base.pilot,
        rows=base.rows,
        RUNS=(cohort,),
        fresh_domains=partial(domains, cohort),
    )
    original = protocol.sources
    extra = [Path(m.__file__) for m in families.values()]

    def sources():
        return original() | {p.name: protocol.b.decoder.sha256_file(p) for p in extra}

    with patch.object(protocol, "probe", config), patch.object(protocol, "sources", sources), domains(cohort):
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--cohort", type=int, required=True, choices=tuple(families))
    parser.add_argument("--collect", action="store_true")
    args, rest = parser.parse_known_args()
    with activate(args.cohort), patch.object(sys, "argv", [sys.argv[0], *rest]):
        if args.collect or "--stdio" in rest:
            base.main()
        else:
            protocol.main()
