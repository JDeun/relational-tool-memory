import argparse
from hashlib import sha256
import json
from math import fsum, isfinite
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from archive_triple_forecast import CELLS, HELD, HISTORY, TOOLS, archive, canonical, collect, inspect
from qwen_archive_fp32_correction import measure
from qwen_gb10_addressed_precision import CAP
from qwen_joint_pair import parent_record
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CONTEXTS, POINTS, QUESTIONS, fit_coefficients
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


def observe():
    cases, tests, calls = [], {}, 0
    digest = sha256()
    for tool in TOOLS:
        history, first = collect(tool, "history", HISTORY, digest, run="178")
        held, second = collect(tool, "held", HELD, digest, run="178")
        tests[tool] = [held.count(cell) for cell in CELLS]
        repairs = []
        for a, b in CONTEXTS:
            index = next(i for i, row in enumerate(history) if row[:2] == (a, b))
            repaired = inspect(tool, archive(tool, "history", index, run="178"), 2)
            assert history[index][2] == repaired
            repairs.append({"index": index, "outcome": repaired})
            digest.update(bytes((a, b, index, repaired)))
        calls += first + second + len(repairs)
        cases.append({"tool": tool, "history": history, "repairs": repairs})
    script = Path(__file__).resolve().parents[1] / "reference" / "m4-archive-cold-start-state.mjs"
    raw = subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(script)], input=canonical(cases), timeout=10)
    assert calls == 4616
    return json.loads(raw), tests, {"physicalCalls": calls, "evidenceDigest": digest.hexdigest(), "traceDigest": sha256(raw).hexdigest()}


def qualified(counts):
    selected = [[], []]
    for i, (a, b) in enumerate(CONTEXTS):
        successes, failures = counts[2 * i:2 * i + 2]
        total = successes + failures
        if total:
            selected[a].append((b, (failures + 0.5) / (total + 1)))
    return selected


def readings(trace):
    return {f"{entry['tool']}/{entry['mask']}/{phase}": qualified(counts)
            for entry in trace for phase, counts in entry["counts"].items()}


def assess(record, trace, tests, calibration, requests):
    odds = record["odds"]
    assert odds.keys() == requests.keys()
    groups = []
    for index, (question, reference) in enumerate(zip(QUESTIONS, calibration, strict=True)):
        _, anchors, slopes = fit_coefficients(reference, POINTS)
        for episode in trace:
            tool, mask = episode["tool"], episode["mask"]
            forecasts, direct = {}, {}
            for phase in episode["counts"]:
                key = f"{tool}/{mask}/{phase}"
                assert len(odds[key]) == len(QUESTIONS)
                by_left = odds[key][index]["oddsByLeft"]
                assert all(isfinite(value) for row in by_left for value in row)
                forecasts[phase] = {(a, b): probability(value, anchors[a][b], slopes[a][b])
                                    for a, (asked, got) in enumerate(zip(requests[key], by_left, strict=True))
                                    for (b, _), value in zip(asked, got, strict=True)}
                direct[phase] = {(a, b): p for a, asked in enumerate(requests[key]) for b, p in asked}
            missing = CONTEXTS[mask]
            absent = ("empty", "partial", "retracted")
            present = ("observed", "erroneous", "restored")
            assert all(missing not in forecasts[key] for key in absent)
            assert all(missing in forecasts[key] for key in present)
            trend = 1 if direct["erroneous"][missing] > direct["observed"][missing] else -1
            movement = trend * (forecasts["erroneous"][missing] - forecasts["observed"][missing])
            restored = abs(forecasts["restored"][missing] - forecasts["observed"][missing])
            stable = max(abs(values[addr] - value) for values in forecasts.values()
                         for addr, value in forecasts["empty"].items())
            held = tests[tool]
            contexts = [(i, addr) for i, addr in enumerate(CONTEXTS) if addr in forecasts["empty"]]
            accepted = sum(held[2 * i] + held[2 * i + 1] for i, _ in contexts)
            assert accepted > 0
            error = {method: fsum(held[2 * i] * rates[addr]**2 + held[2 * i + 1] * (1 - rates[addr])**2
                                  for i, addr in contexts) / accepted
                     for method, rates in (("addressed", forecasts["empty"]), ("direct", direct["empty"]))}
            coverage = accepted / HELD
            gap = error["addressed"] - error["direct"]
            groups.append({"tool": tool, "mask": mask, "wording": question, "supportedHeld": accepted,
                           "abstainedHeld": HELD - accepted, "coverage": coverage, "brier": error, "directGap": gap,
                           "signedChange": movement, "unchangedError": stable, "restoreError": restored,
                           "missingPhaseAbstentions": len(absent), "knownPhasePredictions": len(present),
                           "keep": movement >= 0.0001 and max(restored, stable) <= 1e-6 and coverage >= 0.5 and gap <= 0.005})
    assert len(groups) == 16
    return {"groups": groups, "maskComparisons": len(groups), "physicalEpisodes": len(trace),
            "heldAbstentionsAcrossWordings": sum(row["abstainedHeld"] for row in groups),
            "keep": all(row["keep"] for row in groups)}


if __name__ == "__main__":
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
    raw = (RESULTS / "rtm-autoresearch-157.json").read_bytes()
    calibration = json.loads(raw)
    assert calibration["run"] == "157" and calibration["scores"]["keep"]
    assert (calibration["calibrationFixtureDigest"], calibration["parentDigest"], calibration["weightsDigest"]) == (
        digest, parent_digest, weights["sha256"])
    trace, tests, evidence = observe()
    requests = readings(trace)
    fields = ("model", "revision", "files", "device", "precision", "pytorch", "cuda", "gpu", "transformers", "parentDigest", "weightsDigest")
    identity = {"run": "178", **{key: calibration[key] for key in fields}, **evidence,
                "fixtureDigest": digest, "calibrationDigest": sha256(raw).hexdigest()}
    if args.checkpoint:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        tensors = load_weights(args.parent_receipts, weights)
        start = monotonic()
        record = {**identity, **measure(args.checkpoint, tensors, requests, inference_batch=1)}
        assert monotonic() - start <= CAP
    else:
        record = json.loads(args.verify.read_bytes())
    assert all(record[key] == value for key, value in identity.items())
    assert 0 < record["inferenceSeconds"] < record["seconds"] <= CAP and record["peakAllocatedBytes"] > 0
    verify_or_print({**record, "scores": assess(record, trace, tests, calibration["reports"], requests)}, args.verify)
