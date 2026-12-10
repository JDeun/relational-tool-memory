import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import comb, fsum, isclose
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic

import torch

from qwen35_checkpoint import FILES, MODEL, REVISION
from qwen_joint_pair import examples, parent_record, teacher
from qwen_joint_pair_cue import frozen_readout, scales
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_pair_unequal import CAP_SECONDS, REVISIONS, addressed_input_registry, normalize
from qwen_physical_readout import decoder_job
from two_mode_factorized import verify_or_print


TOOLS = ("compression", "csv")
ARMS = ("normalized", "shrink")
QUESTIONS = (
    "The earlier call returned {cue}. Is the later call likely to return 1? Answer:",
    "Given outcome {cue} from the first operation, predict whether the next outcome equals one. Answer:",
)


def physical_fixture():
    evidence = sha256()
    cases, calls = [], 0
    for tool in TOOLS:
        for n in (4, 8):
            for rare in (0, 1):
                for truth in (1, 3):
                    for count in range(n + 1):
                        pairs = []
                        reread = None
                        for cue in (0, 1):
                            frequency = n if cue == rare else 32 - n
                            positives = count if cue == rare else frequency * (4 - truth) // 4
                            for index in range(frequency):
                                observed = []
                                for role, expected in enumerate((cue, int(index < positives))):
                                    sample = sha256(f"rtm/151/{tool}/{n}/{rare}/{truth}/{count}/{cue}/{index}/{role}".encode()).digest()
                                    config = sample[0] & 1
                                    decode = decoder_job(tool, config, sample[1:])
                                    option = config ^ expected
                                    result = decode(option)
                                    assert result == expected
                                    calls += 1
                                    observed.append(result)
                                    evidence.update(sample + bytes((option, result)))
                                    if cue == rare and index == 0 and role == 1:
                                        reread = decode(option)
                                        assert reread == result
                                        calls += 1
                                        evidence.update(sample + bytes((option, reread)))
                                pairs.append(observed)
                        assert reread is not None
                        cases.append({"tool": tool, "rare": rare, "n": n, "truth": truth, "count": count,
                                      "pairs": pairs, "reread": reread})
    assert len(cases) == 112 and calls == 7280
    script = Path(__file__).resolve().parents[1] / "reference" / "m4-pair-sparse-fixture.mjs"
    encoded = subprocess.check_output([os.environ.get("RTM_NODE", "node"), str(script)],
                                      input=json.dumps(cases).encode(), timeout=30)
    return json.loads(encoded), {"physicalCalls": calls, "evidenceDigest": evidence.hexdigest(),
                                 "physicalFixtureDigest": sha256(encoded).hexdigest()}


def sample_weight(case):
    n, k, truth = (case[key] for key in ("n", "count", "truth"))
    return comb(n, k) * truth**k * (4 - truth)**(n - k), 4**n


def validate_weights(cases):
    mass = defaultdict(int)
    for case in cases:
        key = tuple(case[field] for field in ("tool", "n", "rare", "truth"))
        numerator, denominator = sample_weight(case)
        assert 0 < numerator <= denominator
        mass[key] += numerator
    assert len(mass) == 16 and all(value == 4**key[1] for key, value in mass.items())
    return len(mass)


def addressed_row(case, revision, arm):
    cue = case["rare"]
    vector = case[revision]["vector"]
    if arm == "normalized":
        return cue, 32, 0, normalize(vector, cue)
    count = case["dirtyCount"] if revision == "dirty" else case["count"]
    probability = (count + 1) / (case["n"] + 2)
    row_mass = vector[25] / 2
    offset = cue * 5
    row = [row_mass * (1 - probability), row_mass * probability, 0, 0, 0]
    return cue, 32, 0, vector[:offset] + row + vector[offset + 5:]


def measure(checkpoint, fixture, cases, weights, device):
    calibration = examples(fixture["train"])
    neutral = [row for row in calibration if row[2] == 8]
    registry, register = addressed_input_registry()
    train = register(calibration)
    anchor = register(neutral)
    keys = [{arm: register([addressed_row(case, rev, arm) for rev in REVISIONS]) for arm in ARMS}
            for case in cases]

    def evaluate(read, started):
        reports = []
        for question in QUESTIONS:
            logits = dict(zip(registry, read(list(registry.values()), question), strict=True))
            anchors = [logits[key] for key in anchor]
            fitted = [logits[key] for key in train]
            predictions = [{arm: [logits[key] for key in indices[arm]] for arm in ARMS} for indices in keys]
            reports.append({"anchor": anchors, "calibration": fitted, "coefficients": scales(fitted, teacher(calibration), anchors)["byCue"],
                            "predictions": predictions, "uniqueInputs": len(registry)})
            print(f"151: {device.type} wording {len(reports)} completed at {monotonic() - started:.1f}s",
                  file=sys.stderr, flush=True)
        return reports

    return frozen_readout(checkpoint, weights, device, CAP_SECONDS[device.type], evaluate)


def score(record, fixture, cases):
    assert (record["model"], record["revision"], record["files"], record["precision"], record["transformers"]) == (
        MODEL, REVISION, FILES, "float32", "5.14.0")
    device = record["device"]
    assert 0 < record["seconds"] <= CAP_SECONDS[device]
    if device == "cuda":
        assert record["gpu"] == "NVIDIA GB10"
    else:
        assert (record["system"], record["architecture"]) == ("Darwin", "arm64")
    training = teacher(examples(fixture["train"]))
    scored = []
    for question, report in zip(QUESTIONS, record["reports"], strict=True):
        anchor, coefficients = report["anchor"], report["coefficients"]
        expected = scales(report["calibration"], training, anchor)["byCue"]
        assert all(isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in zip(expected, coefficients, strict=True))
        groups = defaultdict(list)
        for case, raw in zip(cases, report["predictions"], strict=True):
            cue, n, p = case["rare"], case["n"], case["truth"] / 4
            count = case["count"]
            direction = 1 if case["dirtyCount"] > count else -1
            forecasts = {arm: ((torch.tensor(raw[arm], dtype=torch.float64) - anchor[cue]) * coefficients[cue]).sigmoid().tolist()
                         for arm in ARMS}
            excess = {arm: 2 * (values[0] - p)**2 for arm, values in forecasts.items()}
            excess.update(directRaw=2 * (count / n - p)**2, directShrink=2 * ((count + 1) / (n + 2) - p)**2)
            repair = {arm: ((dirty - clean) * direction, abs(restored - clean))
                      for arm, (clean, dirty, restored) in forecasts.items()}
            numerator, denominator = sample_weight(case)
            groups[(case["tool"], n)].append((numerator / denominator / 4, excess, repair))
        for (tool, n), rows in groups.items():
            assert fsum(weight for weight, _, _ in rows) == 1
            excess = {arm: fsum(weight * risk[arm] for weight, risk, _ in rows)
                      for arm in (*ARMS, "directRaw", "directShrink")}
            repairs = {arm: {"minSignedChange": min(repair[arm][0] for _, _, repair in rows),
                             "restoreError": max(repair[arm][1] for _, _, repair in rows)} for arm in ARMS}
            gain = excess["normalized"] - excess["shrink"]
            shrink = repairs["shrink"]
            passed = (gain >= -0.002 and excess["shrink"] - excess["directShrink"] <= 0.02
                      and shrink["minSignedChange"] >= 0.001 and shrink["restoreError"] <= 1e-6)
            scored.append({"tool": tool, "wording": question, "rareSupport": n, "excessBrier": excess,
                           "gain": gain, "repairs": repairs, "passCondition": passed})
    assert len(scored) == 8
    gain = median(row["gain"] for row in scored)
    return {"rows": scored, "medianGain": gain, "keep": gain >= 0.01 and all(row["passCondition"] for row in scored)}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    args = parser.parse_args()
    cases, observed = physical_fixture()
    distributions = validate_weights(cases)
    if not (args.checkpoint or args.verify):
        print(json.dumps({**observed, "cases": len(cases), "distributions": distributions}, indent=2))
        return
    raw = sys.stdin.buffer.read()
    fixture = json.loads(raw)
    assert fixture["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    addressed = parent["stages"][1]["data"]["weights"]
    identity = {"run": "151", "calibrationFixtureDigest": digest, "parentDigest": parent_digest,
                "weightsDigest": addressed["sha256"], **observed}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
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
