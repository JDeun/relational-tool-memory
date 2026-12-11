import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from qwen_archive_fp32_correction import changes, measure
from qwen_archive_triple_transfer import cohorts, score
from qwen_gb10_addressed_precision import CAP
from qwen_joint_pair import parent_record
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CALIBRATION
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    assert json.loads(raw)["schema"] == "rtm/m4-pair-lm-fixture/1"
    fixture = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(fixture)
    weights = parent["stages"][1]["data"]["weights"]
    source = {run: (RESULTS / f"rtm-autoresearch-{run}.json").read_bytes() for run in (168, 170)}
    archive, fp32 = (json.loads(data) for data in source.values())
    assert fp32["run"] == "170" and fp32["scores"]["keep"] and fp32["precision"] == "float32"
    assert fp32["archive168Digest"] == sha256(source[168]).hexdigest()
    assert (fp32["fixtureDigest"], fp32["parentDigest"], fp32["weightsDigest"]) == (fixture, parent_digest, weights["sha256"])
    fields = ("model", "revision", "files", "cuda", "pytorch", "gpu", "transformers", "precision", "device",
              "fixtureDigest", "parentDigest", "weightsDigest", "evidenceDigest", "archive168Digest")
    identity = {"run": "172", **{key: fp32[key] for key in fields}, "mergeDtype": "torch.bfloat16",
                "fp32Control170Digest": sha256(source[170]).hexdigest()}
    inputs = cohorts(archive)
    if args.checkpoint:
        if not args.parent_receipts:
            parser.error("--checkpoint requires --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        parameters = load_weights(args.parent_receipts, weights)
        standards = [(b, p) for p in CALIBRATION for b in (0, 1)]
        measured = measure(args.checkpoint, parameters, {"calibration": [standards] * 2, **inputs},
                           merged_residual_dtype=torch.bfloat16)
        calibration = measured["odds"].pop("calibration")
        record = {**identity, **measured, "calibration": calibration}
    else:
        record = json.loads(args.verify.read_bytes())
        failed, completed = record["attempts"]
        assert (failed["ordinal"], failed["exitStatus"], failed["status"], failed["stage"], failed["reason"]) == (
            1, 1, "incomplete", "checkpointCudaTransfer", "CUDA_ERROR_OUT_OF_MEMORY")
        assert len(bytes.fromhex(failed["logSha256"])) == 32
        assert (completed["ordinal"], completed["exitStatus"], completed["status"]) == (2, 0, "completed")
        assert completed["hostMemoryAvailableKiB"] > 0
    assert all(record[key] == value for key, value in identity.items())
    assert 0 < record["inferenceSeconds"] < record["seconds"] <= CAP
    assert 0 < record["peakAllocatedBytes"] <= record["peakReservedBytes"]
    tools = [group["tool"] for group in archive["groups"]]
    result = score(record, record, archive, inputs)
    direction = {"fp32": changes(fp32["odds"], inputs, tools), "roundedMerge": changes(record["odds"], inputs, tools)}
    reproduced = any(group["minSignedChange"] < 0.0001 for group in result["groups"])
    verify_or_print({**record, "scores": result, "direction": direction, "reproducedDirectionFailure": reproduced}, args.verify)


if __name__ == "__main__":
    main()
