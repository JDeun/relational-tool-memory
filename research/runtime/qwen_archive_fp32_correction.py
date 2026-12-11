import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import torch

from qwen_archive_triple_transfer import cohorts, score
from qwen_gb10_addressed_precision import CAP
from qwen_joint_pair import INFERENCE_BATCH, parent_record
from qwen_joint_pair_cue import frozen_readout
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CONTEXTS, POINTS, QUESTIONS, addressed
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


def measure(checkpoint, weights, inputs, *, merged_residual_dtype=None, inference_batch=INFERENCE_BATCH):
    device = torch.device("cuda:0")
    assert torch.cuda.get_device_capability(device) == (12, 1)
    torch.cuda.reset_peak_memory_stats(device)

    def evaluate(read, _started):
        results = {
            name: [{"oddsByLeft": [read([addressed(b, p) for b, p in values], question.replace("{a}", str(a)))
                                   for a, values in enumerate(points)]} for question in QUESTIONS]
            for name, points in inputs.items()
        }
        torch.cuda.synchronize(device)
        return results

    started = monotonic()
    result = frozen_readout(checkpoint, weights, device, CAP, evaluate, merged_residual_dtype=merged_residual_dtype,
                            inference_batch=inference_batch)
    odds = result.pop("reports")
    inference = result.pop("seconds")
    return {**result, "odds": odds, "inferenceSeconds": inference, "seconds": monotonic() - started,
            "peakAllocatedBytes": torch.cuda.max_memory_allocated(device),
            "peakReservedBytes": torch.cuda.max_memory_reserved(device)}


def changes(odds, inputs, tools):
    rows = []
    for tool in tools:
        clean, dirty = f"{tool}/baseline", f"{tool}/dirty"
        for index, question in enumerate(QUESTIONS):
            first, second = (odds[key][index]["oddsByLeft"] for key in (clean, dirty))
            signed = []
            for a, b in CONTEXTS:
                p, q = (inputs[key][a][b][1] for key in (clean, dirty))
                if p != q:
                    signed.append((second[a][b] - first[a][b]) * (1 if q > p else -1))
            rows.append({"tool": tool, "wording": question, "forward": sum(value > 0 for value in signed),
                         "tied": sum(value == 0 for value in signed), "reversed": sum(value < 0 for value in signed),
                         "minSignedLogOddsChange": min(signed)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    assert json.loads(raw)["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    weights = parent["stages"][1]["data"]["weights"]
    original, evidence, comparison = [(RESULTS / f"rtm-autoresearch-{run}.json").read_bytes() for run in (157, 168, 169)]
    calibration, archive, bf16 = map(json.loads, (original, evidence, comparison))
    assert bf16["archiveDigest"] == sha256(evidence).hexdigest() and bf16["run"] == "169" and not bf16["scores"]["keep"]
    assert calibration["run"] == "157" and calibration["device"] == "cuda" and calibration["scores"]["keep"]
    assert calibration["calibrationFixtureDigest"] == bf16["fixtureDigest"] == digest
    for reference in (bf16, calibration):
        assert reference["parentDigest"] == parent_digest and reference["weightsDigest"] == weights["sha256"]
    fields = ("model", "revision", "files", "cuda", "pytorch", "gpu")
    assert all(bf16[key] == calibration[key] for key in fields)
    assert bf16["packages"]["transformers"] == calibration["transformers"]
    identity = {**{key: bf16[key] for key in fields}, "run": "170", "parentDigest": parent_digest,
                "weightsDigest": weights["sha256"], "fixtureDigest": digest, "transformers": calibration["transformers"],
                "evidenceDigest": archive["evidenceDigest"],
                "calibration157Digest": sha256(original).hexdigest(), "archive168Digest": sha256(evidence).hexdigest(),
                "bf16Control169Digest": sha256(comparison).hexdigest()}
    inputs = cohorts(archive)
    if args.checkpoint:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        parameters = load_weights(args.parent_receipts, weights)
        record = {**identity, **measure(args.checkpoint, parameters, inputs)}
    else:
        record = json.loads(args.verify.read_bytes())
    assert all(record[key] == value for key, value in identity.items())
    assert record["device"] == "cuda" and record["precision"] == "float32"
    assert 0 < record["inferenceSeconds"] < record["seconds"] <= CAP
    assert 0 < record["peakAllocatedBytes"] <= record["peakReservedBytes"]
    tools = [group["tool"] for group in archive["groups"]]
    scores = score(record, {"calibration": calibration["reports"]}, archive, inputs, POINTS)
    comparison = {"bf16": changes(bf16["odds"], inputs, tools), "float32": changes(record["odds"], inputs, tools)}
    verify_or_print({**record, "scores": scores, "changes": comparison}, args.verify)


if __name__ == "__main__":
    main()
