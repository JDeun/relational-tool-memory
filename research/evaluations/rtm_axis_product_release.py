"""Verify the opt-in axis memory against the real product journal and the existing reader."""

import argparse
import gzip
import json
from dataclasses import replace
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from rtm_batched_axis_memory import evidence
from rtm_selective_diagnostic_release import SelectiveTrial
from rtm_signed_stage_evidence import run_mode

from rtm_model.axis_memory import AxisMemory


def verified_projection(archive, weights):
    memory = AxisMemory.load(weights)
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["run"] == 547 and memory.weights_digest == report["training"]["runs"]["equivariant"]["sha256"]
    largest_delta, restored, labels = 0.0, 0, 0
    for case in report["rows"]:
        observations, points, target, confirmed = evidence(case)
        _, probabilities, ready = memory.project(observations).scores(points)
        expected = case["predictions"]["relationAxisAverage"]
        for p, supported, previous in zip(probabilities.tolist(), ready.tolist(), expected, strict=True):
            assert supported == (previous is not None)
            if supported:
                largest_delta = max(largest_delta, abs(p - previous))
                assert (p >= .5) == (previous >= .5)
            labels += 1
        wrong = [replace(record, rejected=1 - confirmed) if record == target else record for record in observations]
        _, altered, _ = memory.project(wrong).scores(points)
        assert not torch.equal(altered, probabilities)
        corrected = [replace(record, rejected=confirmed) if record == target else record for record in observations]
        _, replayed, restored_ready = memory.project(corrected).scores(points)
        assert torch.equal(replayed, probabilities) and torch.equal(restored_ready, ready)
        restored += 1
    assert largest_delta <= 2e-5 and restored == 256 and labels == 768
    return {"cases": restored, "heldPredictions": labels, "restored": restored, "maxDelta": largest_delta,
            "weightsSha256": memory.weights_digest, "archiveSeal": report["predictionSeal"]}


def compare(baseline, variant):
    comparisons = {}
    for name, arm in variant.items():
        control = baseline[name]
        for key in ("outcomes", "measured", "held", "diagnosticCalls", "challengeCounts", "recovery", "backup"):
            assert arm[key] == control[key], (name, key)
        for index, row in arm["predictions"].items():
            reference, previous = row["reference"], control["predictions"][index]["reference"]
            assert {k: v for k, v in reference.items() if k != "probability"} == {
                k: v for k, v in previous.items() if k != "probability"}
            assert isclose(reference["probability"], previous["probability"], rel_tol=0, abs_tol=1e-6)
        assert all(arm["guards"].values())
        comparisons[name] = {"legacyBrier": control["brier"]["learned"], "axisBrier": arm["brier"]["learned"],
                             "referenceBrier": arm["brier"]["reference"],
                             "gainOverLegacy": control["brier"]["learned"] - arm["brier"]["learned"],
                             "gainOverReference": arm["brier"]["reference"] - arm["brier"]["learned"]}
    return comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--axis-weights", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--release")
    parser.add_argument("--projection-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    projection = verified_projection(args.archive, args.axis_weights)
    if args.projection_only:
        print(json.dumps(projection, indent=2, sort_keys=True))
        return
    if args.checkpoint is None or args.weights is None or not args.release:
        parser.error("A product run requires --checkpoint, --weights and --release.")
    with TemporaryDirectory(prefix="rtm-axis-release-") as folder:
        root = Path(folder)
        baseline, baseline_audit = run_mode(root / "baseline", args.checkpoint.resolve(), args.weights.resolve(),
                                            signed=True, adaptive_trial=SelectiveTrial, verify_backup=True)
        variant, variant_audit = run_mode(root / "axis", args.checkpoint.resolve(), args.weights.resolve(),
                                          signed=True, adaptive_trial=SelectiveTrial, verify_backup=True,
                                          axis_weights=args.axis_weights.resolve())
    assert variant_audit == baseline_audit
    result = {"run": 552, "release": args.release, "projectionReplay": projection, "audit": variant_audit,
              "baseline": baseline, "axis": variant, "comparison": compare(baseline, variant)}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
