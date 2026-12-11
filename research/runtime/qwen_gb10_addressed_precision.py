import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import signal
import sys
from time import monotonic

import torch

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION
from qwen_bridge import QwenBridge
from qwen_gb10_nf4_control import PRECISIONS
from qwen_gb10_nf4_probe import DEVICE, PACKAGES, load_backbone
from qwen_joint_pair import INFERENCE_BATCH, model_input, parent_record
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_joint_triple_readout import CALIBRATION, QUESTIONS, addressed
from qwen_joint_triple_transfer import RESULTS, evaluate, observe, point_sets
from qwen_physical_lora import encode
from two_mode_factorized import verify_or_print


CAP = 180
LAYER_PATH = f"model.language_model.layers.{AFTER_LAYER}"


@torch.no_grad()
def read_cohorts(checkpoint, precision, weights, cohorts):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer, columns, _, hardware = load_backbone(checkpoint, nf4=precision == "nf4")
    bridge = QwenBridge(LAYER_PATH).to(DEVICE).requires_grad_(False)
    bridge.load_state_dict(weights, strict=True)
    assert bridge.projection.dtype == torch.float32
    def read(selected, question):
        odds = []
        for index in range(0, len(selected), INFERENCE_BATCH):
            rows = [addressed(b, p) for b, p in selected[index:index + INFERENCE_BATCH]]
            prompts, memory = model_input(rows, question, "addressed", DEVICE)
            batch = encode(tokenizer, prompts).to(DEVICE)
            forecast = bridge.logits(model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                     position_ids=batch.position_ids)
            odds.extend(forecast[:, columns].double().diff(dim=1).flatten().tolist())
        assert all(isfinite(value) for value in odds)
        return odds

    def read_wordings(points_by_left):
        return [{"oddsByLeft": [read(selected, wording.replace("{a}", str(a)))
                                for a, selected in enumerate(points_by_left)]} for wording in QUESTIONS]

    reports = {name: read_wordings(points) for name, points in cohorts.items()}
    torch.cuda.synchronize(DEVICE)
    return {**hardware, "precision": precision, **reports,
            "bridgeDtype": str(bridge.projection.dtype), "peakAllocatedBytes": torch.cuda.max_memory_allocated(DEVICE),
            "peakReservedBytes": torch.cuda.max_memory_reserved(DEVICE)}


def measure(checkpoint, precision, weights, evidence):
    standards = [(b, p) for p in CALIBRATION for b in (0, 1)]
    points = point_sets(evidence)
    return read_cohorts(checkpoint, precision, weights,
                        {"calibration": [standards, standards], "reports": points, "repeated": points})


def validate(record, identity, precision):
    assert all(record[key] == value for key, value in identity.items())
    assert (record["precision"], record["gpu"], record["computeCapability"], record["bridgeDtype"]) == (
        precision, "NVIDIA GB10", [12, 1], "torch.float32")
    assert (record["system"], record["architecture"]) == ("Linux", "aarch64")
    assert record["packages"] == PACKAGES and record["computeDtype"] == "torch.bfloat16"
    if precision == "nf4":
        assert record["quantizedLinearCount"] > 0 and record["doubleQuant"] is True
        assert (record["quantType"], record["storageDtype"]) == ("nf4", "torch.uint8")
    else:
        assert record["quantizedLinearCount"] == 0 and record["doubleQuant"] is False
        assert (record["quantType"], record["storageDtype"]) == (None, "torch.bfloat16")
    assert 0 < record["seconds"] <= CAP and 0 < record["peakAllocatedBytes"] <= record["peakReservedBytes"]


def grade(records, identity, evidence):
    arms = {}
    points = point_sets(evidence)
    for record, name in zip(records, PRECISIONS, strict=True):
        validate(record, identity, name)
        result = evaluate(record["reports"], evidence, record["calibration"], CALIBRATION)
        max_gap = 0.0
        for first, second in zip(record["reports"], record["repeated"], strict=True):
            for positions, a, b in zip(points, first["oddsByLeft"], second["oddsByLeft"], strict=True):
                assert len(positions) == len(a) == len(b) and all(isfinite(value) for value in b)
                max_gap = max(max_gap, *(abs(x - y) for x, y in zip(a, b, strict=True)))
        for group in result["groups"]:
            del group["rows"]
        arms[name] = {**result, "maxRepeatedLogOddsDifference": max_gap, "keep": result["keep"] and max_gap <= 1e-6}
    base, quantized = records
    assert (base["cuda"], base["pytorch"]) == (quantized["cuda"], quantized["pytorch"])
    differences = []
    for a, b in zip(arms["bf16"]["groups"], arms["nf4"]["groups"], strict=True):
        assert (a["tool"], a["wording"]) == (b["tool"], b["wording"])
        differences.append(b["excessBrier"] - a["excessBrier"])
    return {"arms": arms, "nf4BrierDifference": differences,
            "peakAllocationSaving": 1 - quantized["peakAllocatedBytes"] / base["peakAllocatedBytes"],
            "keep": all(value["keep"] for value in arms.values()) and max(differences) <= 0.005}


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--checkpoint", type=Path)
    actions.add_argument("--combine", nargs=2, type=Path)
    actions.add_argument("--verify", type=Path)
    parser.add_argument("--precision", choices=PRECISIONS)
    parser.add_argument("--parent-receipts", type=Path)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    assert json.loads(raw)["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    parent, binding, parent_digest = parent_record(digest)
    reference = parent["stages"][1]["data"]["weights"]
    evidence = observe()
    transfer = json.loads((RESULTS / "rtm-autoresearch-158.json").read_bytes())
    assert (transfer["evidenceDigest"], transfer["physicalCalls"], transfer["weightsDigest"]) == (
        evidence["evidenceDigest"], evidence["calls"], reference["sha256"])
    identity = {"run": "167", "model": MODEL, "revision": REVISION, "files": FILES, "fixtureDigest": digest,
                "parentDigest": parent_digest, "weightsDigest": reference["sha256"], "layer": LAYER_PATH,
                "evidenceDigest": evidence["evidenceDigest"], "physicalCalls": evidence["calls"]}
    if args.checkpoint:
        if not args.precision or not args.parent_receipts:
            parser.error("--checkpoint requires --precision and --parent-receipts")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"]
        weights = load_weights(args.parent_receipts, reference)
        start = monotonic()
        signal.alarm(CAP)
        record = {**identity, **measure(args.checkpoint, args.precision, weights, evidence), "seconds": monotonic() - start}
        signal.alarm(0)
        validate(record, identity, args.precision)
        verify_or_print(record, None)
    elif args.combine:
        records = [json.loads(path.read_bytes()) for path in args.combine]
        verify_or_print({"records": records, "scores": grade(records, identity, evidence)}, None)
    else:
        archive = json.loads(args.verify.read_bytes())
        verify_or_print({**archive, "scores": grade(archive["records"], identity, evidence)}, args.verify)


if __name__ == "__main__":
    main()
