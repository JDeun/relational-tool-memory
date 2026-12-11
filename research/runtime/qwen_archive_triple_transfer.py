import argparse
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import signal
import sys
from time import monotonic

from archive_triple_forecast import CONTEXTS, HELD, TOOLS, conditional
from qwen35_checkpoint import FILES, MODEL, REVISION
from qwen_gb10_addressed_precision import CAP, LAYER_PATH, read_cohorts, validate
from qwen_joint_pair import parent_record
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CALIBRATION, QUESTIONS, STATES, fit_coefficients
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


def cohorts(archive):
    inputs = {}
    for group in archive["groups"]:
        for state in STATES:
            p = conditional([count + 0.5 for count in group[state]])
            inputs[f"{group['tool']}/{state}"] = [[(0, p[2 * a]), (1, p[2 * a + 1])] for a in (0, 1)]
    return inputs


def brier(values, counts):
    assert len(values) == 4 and len(counts) == 8 and sum(counts) == HELD
    return fsum(counts[2 * i] * p**2 + counts[2 * i + 1] * (1 - p)**2 for i, p in enumerate(values)) / HELD


def score(record, reference, archive, inputs, calibration_points=CALIBRATION):
    reports = record["odds"]
    assert reports.keys() == inputs.keys()
    groups = []
    for index, (question, calibration) in enumerate(zip(QUESTIONS, reference["calibration"], strict=True)):
        _, anchors, slopes = fit_coefficients(calibration, calibration_points)
        for group in archive["groups"]:
            tool = group["tool"]
            forecasts, observed = {}, {}
            for state in STATES:
                name = f"{tool}/{state}"
                assert len(reports[name]) == len(QUESTIONS)
                odds = reports[name][index]["oddsByLeft"]
                assert len(odds) == 2 and all(len(values) == 2 and all(isfinite(x) for x in values) for values in odds)
                forecasts[state] = [probability(odds[a][b], anchors[a][b], slopes[a][b]) for a, b in CONTEXTS]
                observed[state] = [inputs[name][a][b][1] for a, b in CONTEXTS]
            assert observed["baseline"] == observed["restored"] == group["forecasts"]["triple"]
            risks = {name: brier(values, group["heldCounts"]) for name, values in group["forecasts"].items()}
            assert all(abs(risks[name] - value) <= 1e-12 for name, value in group["brier"].items())
            risks["addressed"] = brier(forecasts["baseline"], group["heldCounts"])
            changes = [dirty - clean for dirty, clean in zip(forecasts["dirty"], forecasts["baseline"], strict=True)]
            observed_changes = [dirty - clean for dirty, clean in zip(observed["dirty"], observed["baseline"], strict=True)]
            directions = [change * (1 if actual > 0 else -1) for change, actual in zip(changes, observed_changes, strict=True)
                          if actual != 0]
            unchanged = [abs(change) for change, actual in zip(changes, observed_changes, strict=True) if actual == 0]
            restoration = max(abs(restored - clean) for restored, clean in zip(
                forecasts["restored"], forecasts["baseline"], strict=True))
            minimum_change = min(directions)
            unchanged_error = max(unchanged, default=0.0)
            loss = risks["addressed"] - risks["triple"]
            gain = risks["pair"] - risks["addressed"]
            passed = loss <= 0.005 and gain >= 0.005 and minimum_change >= 0.0001
            groups.append({"tool": tool, "wording": question, "forecast": forecasts, "brier": risks,
                           "directGap": loss, "pairGain": gain, "changedRows": len(directions),
                           "minSignedChange": minimum_change, "unchangedError": unchanged_error,
                           "restoreError": restoration, "keep": passed and max(unchanged_error, restoration) <= 1e-6})
    return {"groups": groups, "keep": len(groups) == 4 and all(group["keep"] for group in groups)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    args = parser.parse_args()
    fixture = sys.stdin.buffer.read()
    assert json.loads(fixture)["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(fixture).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    weights = parent["stages"][1]["data"]["weights"]
    prior = (RESULTS / "rtm-autoresearch-167.json").read_bytes()
    evidence = (RESULTS / "rtm-autoresearch-168.json").read_bytes()
    earlier = json.loads(prior)
    archive = json.loads(evidence)
    reference = earlier["records"][0]
    assert (reference["run"], reference["fixtureDigest"], reference["parentDigest"], reference["weightsDigest"]) == (
        "167", digest, parent_digest, weights["sha256"])
    assert reference["precision"] == "bf16" and earlier["scores"]["arms"]["bf16"]["keep"]
    assert archive["run"] == "168" and archive["keep"] and archive["physicalCalls"] == 4640
    assert [group["tool"] for group in archive["groups"]] == list(TOOLS) and archive["heldPerTool"] == HELD
    inputs = cohorts(archive)
    identity = {"run": "169", "model": MODEL, "revision": REVISION, "files": FILES, "fixtureDigest": digest,
                "parentDigest": parent_digest, "weightsDigest": weights["sha256"], "layer": LAYER_PATH,
                "calibrationDigest": sha256(prior).hexdigest(), "archiveDigest": sha256(evidence).hexdigest(),
                "evidenceDigest": archive["evidenceDigest"], "physicalCalls": archive["physicalCalls"]}
    if args.checkpoint:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        parameters = load_weights(args.parent_receipts, weights)
        started = monotonic()
        signal.alarm(CAP)
        measured = read_cohorts(args.checkpoint, "bf16", parameters, inputs)
        signal.alarm(0)
        odds = {key: measured.pop(key) for key in inputs}
        record = {**identity, **measured, "odds": odds, "seconds": monotonic() - started}
    else:
        record = json.loads(args.verify.read_bytes())
    validate(record, identity, "bf16")
    assert all(record[key] == reference[key] for key in ("cuda", "pytorch", "packages"))
    verify_or_print({**record, "scores": score(record, reference, archive, inputs)}, args.verify)


if __name__ == "__main__":
    main()
