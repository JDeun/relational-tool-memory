"""Compare frozen-model RTM readouts against exact and learned direct forecasts."""

import argparse
import json
from pathlib import Path

import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial

from rtm_model.revision_evidence import digest
from rtm_model.revision_memory import RevisionWeights

DEVELOPMENT = (669, 674, 677)
PROSPECTIVE = 679


def development_rows(run, path, weights):
    trial.select_fixture(run)
    archive = fresh.read(path)
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    if run == 669:
        evidence = sealed
        cases = fresh.signed_cases(evidence, weights)
    else:
        prepared = sealed["prepared"]
        fresh.check_evidence(prepared, weights)
        evidence, cases = prepared["evidence"], prepared["cases"]
    observed = {}
    for entry in evidence["scopes"]:
        meta, split = entry["meta"], entry["split"]
        for row, packet in zip(entry["rows"], archive["outcomes"][meta["name"]], strict=True):
            observed[row["query"]["attempt"]] = trial.verified_outcome(meta, row, packet, archive["seal"], split)
    assert observed.keys() == {case["attempt"] for case in cases}
    return {"seal": archive["seal"], "cases": [case | {"observed": observed[case["attempt"]]} for case in cases]}


def dataset(args, weights):
    cohorts = {str(run): development_rows(run, path, weights)
               for run, path in zip(DEVELOPMENT, args.archives, strict=True)}
    assert all(len(item["cases"]) == 1024 for item in cohorts.values())
    fresh.write(args.output, {"run": 678, "cohorts": cohorts})
    print(json.dumps({key: item["seal"] for key, item in cohorts.items()}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-weights", type=Path, required=True)
    phases = parser.add_subparsers(dest="phase", required=True)
    assemble = phases.add_parser("dataset")
    assemble.add_argument("--archives", nargs=len(DEVELOPMENT), type=Path, required=True)
    assemble.add_argument("--output", type=Path, required=True)
    assemble.set_defaults(run=dataset)
    collect = phases.add_parser("prepare")
    collect.add_argument("--checkpoint", type=Path, required=True)
    collect.add_argument("--weights", type=Path, required=True)
    collect.add_argument("--release", required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--startup-timeout", type=float, default=360)
    collect.set_defaults(run=fresh.prepare, reuse_prefix=True)
    args = parser.parse_args()
    trial.select_fixture(PROSPECTIVE)
    args.run(args, RevisionWeights.load(args.revision_weights))


if __name__ == "__main__":
    main()
