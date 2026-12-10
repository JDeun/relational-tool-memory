import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isclose
import os
from pathlib import Path
from statistics import median
from struct import pack
import subprocess
import sys
from time import monotonic

import torch

from qwen35_checkpoint import FILES, MODEL, REVISION
from qwen_joint_pair import examples, parent_record, teacher
from qwen_joint_pair_cue import frozen_readout, probabilities, scales
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_physical_readout import decoder_job
from two_mode_factorized import verify_or_print


QUESTIONS = (
    "The upstream result is {cue}. Will the downstream result equal one? Answer:",
    "After an earlier result of {cue}, is outcome 1 expected next? Answer:",
)
TOOLS = ("compression", "csv")
PREVALENCE = (4, 8, 16, 24, 28)
REVISIONS = ("clean", "dirty", "restored")
ARMS = ("raw", "normalized")
CAP_SECONDS = {"cuda": 180, "cpu": 420}


def physical_fixture():
    evidence = sha256()
    cases, calls = [], 0
    for tool in TOOLS:
        for prevalence in PREVALENCE:
            for rule in (0, 1):
                pairs = []
                for cue, frequency in enumerate((prevalence, 32 - prevalence)):
                    positives = frequency * (1 + 2 * (cue ^ rule)) // 4
                    for index in range(frequency):
                        observed = []
                        for role, expected in enumerate((cue, int(index < positives))):
                            sample = sha256(f"rtm/150/{tool}/{prevalence}/{rule}/{cue}/{index}/{role}".encode()).digest()
                            config = sample[0] & 1
                            result = decoder_job(tool, config, sample[1:])(config ^ expected)
                            assert result == expected
                            calls += 1
                            observed.append(result)
                            evidence.update(sample + bytes((config, result)))
                        pairs.append(observed)
                cases.append({"tool": tool, "prevalence": prevalence, "rule": rule, "pairs": pairs})
    assert calls == 1280
    script = Path(__file__).resolve().parents[1] / "reference" / "m4-pair-observed-fixture.mjs"
    encoded = subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(script)],
                                      input=json.dumps(cases).encode(), timeout=30)
    return json.loads(encoded), {"physicalCalls": calls, "evidenceDigest": evidence.hexdigest(),
                                 "physicalFixtureDigest": sha256(encoded).hexdigest()}


def selected_segment(vector, cue):
    return vector[cue * 5:cue * 5 + 5]


def normalize(vector, cue):
    offset = cue * 5
    row = selected_segment(vector, cue)
    weight = fsum(row)
    balanced_weight = vector[25] / 2
    assert weight > 0
    if isclose(weight, balanced_weight, rel_tol=0, abs_tol=1e-15):
        return vector
    return vector[:offset] + [value * balanced_weight / weight for value in row] + vector[offset + 5:]


def addressed_rows(case, revision, arm):
    vector = case[revision]["vector"]
    return [(cue, 32, 0, normalize(vector, cue) if arm == "normalized" else vector) for cue in (0, 1)]


def addressed_input_registry():
    registry = {}

    def register(rows):
        keys = []
        for row in rows:
            cue, _, _, vector = row
            # These six coordinates and the cue fully specify this addressed FP32 input.
            key = (cue, pack(">6f", *selected_segment(vector, cue), vector[25]))
            registry.setdefault(key, row)
            keys.append(key)
        return keys

    return registry, register


def measure(checkpoint, fixture, cases, weights, device):
    calibration = examples(fixture["train"])
    neutral = [row for row in calibration if row[2] == 8]
    registry, register = addressed_input_registry()
    anchor_keys, train_keys = register(neutral), register(calibration)
    coordinates = [{arm: {revision: register(addressed_rows(case, revision, arm)) for revision in REVISIONS}
                    for arm in ARMS} for case in cases]
    for case, indexed in zip(cases, coordinates, strict=True):
        if case["prevalence"] == 16:
            assert indexed["raw"] == indexed["normalized"]

    def evaluate(read, started):
        reports = []
        for question in QUESTIONS:
            logits = dict(zip(registry, read(list(registry.values()), question), strict=True))

            def retrieve(keys):
                return [logits[key] for key in keys]

            anchor, fitted = retrieve(anchor_keys), retrieve(train_keys)
            predictions = [{arm: {revision: retrieve(indices) for revision, indices in modes[arm].items()} for arm in ARMS}
                           for modes in coordinates]
            reports.append({"anchor": anchor, "calibration": fitted, "coefficients": scales(fitted, teacher(calibration), anchor)["byCue"],
                            "predictions": predictions, "uniqueInputs": len(registry)})
            print(f"150: {device.type} wording {len(reports)} completed at {monotonic() - started:.1f}s",
                  file=sys.stderr, flush=True)
        return reports

    return frozen_readout(checkpoint, weights, device, CAP_SECONDS[device.type], evaluate)


def score(record, fixture, cases):
    assert (record["model"], record["revision"], record["files"]) == (MODEL, REVISION, FILES)
    assert (record["precision"], record["transformers"]) == ("float32", "5.14.0")
    device = record["device"]
    assert 0 < record["seconds"] <= CAP_SECONDS[device]
    if device == "cuda":
        assert record["gpu"] == "NVIDIA GB10"
    else:
        assert (record["system"], record["architecture"]) == ("Darwin", "arm64")
    training = teacher(examples(fixture["train"]))
    rows, balanced = [], []
    for question, report in zip(QUESTIONS, record["reports"], strict=True):
        anchor = report["anchor"]
        expected = scales(report["calibration"], training, anchor)["byCue"]
        coefficients = report["coefficients"]
        assert all(isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(expected, coefficients, strict=True))
        groups = defaultdict(list)
        for case, logits in zip(cases, report["predictions"], strict=True):
            direct = torch.tensor(case["clean"]["direct"], dtype=torch.float64)
            dirty_direct = torch.tensor(case["dirty"]["direct"], dtype=torch.float64)
            direction = (dirty_direct - direct).sign()
            forecasts = {arm: [probabilities(logits[arm][revision], anchor, coefficients) for revision in REVISIONS]
                         for arm in ARMS}
            if case["prevalence"] == 16:
                balanced.append(max((a - b).abs().max().item() for a, b in zip(*forecasts.values(), strict=True)))
                continue
            comparison = {}
            for arm, (clean, dirty, restored) in forecasts.items():
                comparison[arm] = {"excessBrier": (2 * (clean - direct).square()).mean().item(),
                                   "minSignedChange": ((dirty - clean) * direction).min().item(),
                                   "restoreError": (clean - restored).abs().max().item()}
            groups[(case["tool"], case["prevalence"])].append(comparison)
        for (tool, prevalence), profiles in groups.items():
            assert len(profiles) == 2
            excess = {arm: fsum(row[arm]["excessBrier"] for row in profiles) / 2 for arm in ARMS}
            min_delta = {arm: min(row[arm]["minSignedChange"] for row in profiles) for arm in ARMS}
            restore = {arm: max(row[arm]["restoreError"] for row in profiles) for arm in ARMS}
            gain = excess["raw"] - excess["normalized"]
            passed = (excess["normalized"] <= 0.02 and gain >= -0.002 and min_delta["normalized"] >= 0.001
                      and restore["normalized"] <= 1e-6)
            rows.append({"tool": tool, "wording": question, "leftZeroCount": prevalence, "excessBrier": excess,
                         "gain": gain, "minSignedChange": min_delta, "restoreError": restore, "passCondition": passed})

    assert len(rows) == 16 and len(balanced) == 8
    median_gain = median(row["gain"] for row in rows)
    balanced_error = max(balanced)
    return {"rows": rows, "balancedMaxError": balanced_error, "medianGain": median_gain,
            "keep": balanced_error <= 1e-6 and median_gain >= 0.01 and all(row["passCondition"] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    action.add_argument("--check-fixture", action="store_true")
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    fixture = json.loads(raw)
    assert fixture["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    addressed = parent["stages"][1]["data"]["weights"]
    cases, observed = physical_fixture()
    identity = {"run": "150", "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
                "weightsDigest": addressed["sha256"], **observed}
    if args.check_fixture:
        verify_or_print(identity, None)
        return
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
        if record.get("status") == "incomplete":
            assert record["exitStatus"] != 0 and record["predictionBytes"] == 0
            return
    else:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"], "changed parent receipts"
        weights = load_weights(args.parent_receipts, addressed)
        device = torch.device("cpu" if args.cpu_control else "cuda:0")
        record = {**identity, **measure(args.checkpoint, fixture, cases, weights, device)}
    verify_or_print({**record, "scores": score(record, fixture, cases)}, args.verify)


if __name__ == "__main__":
    main()
