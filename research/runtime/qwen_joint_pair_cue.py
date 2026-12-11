import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import platform
import signal
from statistics import median
import sys
from time import monotonic

import torch

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_joint_pair import INFERENCE_BATCH, examples, model_input, parent_record, slope, teacher
from qwen_joint_pair_receipts import load_weights, read_receipts
from qwen_physical_lora import encode
from two_mode_factorized import verify_or_print


QUESTIONS = (
    "Given first outcome {cue}, is the second recorded outcome a 1? Answer:",
    "Observation A returned {cue}. Will observation B return one? Answer:",
    "The earlier step ended with result {cue}. Is result 1 expected from the later step? Answer:",
)
CAP_SECONDS = 180
CPU_CAP_SECONDS = 300


def scales(odds, target, anchor):
    common = slope(odds, target, anchor)
    centered = torch.tensor(odds, dtype=torch.float64).reshape(-1, 2) - torch.tensor(anchor, dtype=torch.float64)
    truth = target.reshape(-1, 2).logit()
    each = ((centered * truth).sum(dim=0) / centered.square().sum(dim=0).clamp_min(1e-12)).clamp_min(1e-6)
    return {"common": [common, common], "byCue": each.tolist()}


def probabilities(odds, anchor, coefficients):
    centered = torch.tensor(odds, dtype=torch.float64).reshape(-1, 2) - torch.tensor(anchor, dtype=torch.float64)
    return (centered * torch.tensor(coefficients, dtype=torch.float64)).sigmoid().flatten()


@torch.no_grad()
def frozen_readout(checkpoint, weights, device, cap, evaluate, *, merged_residual_dtype=None, inference_batch=INFERENCE_BATCH):
    import transformers

    from qwen_bridge import QwenBridge

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer = load_checkpoint(checkpoint)
    model.to(device)
    signal.alarm(cap)
    started = monotonic()
    tokenizer.padding_side = "left"
    bridge = QwenBridge(f"model.language_model.layers.{AFTER_LAYER}").to(device)
    bridge.load_state_dict(weights, strict=True)
    ids = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(row) == 1 for row in ids) and ids[0] != ids[1]
    columns = [row[0] for row in ids]

    def read(rows, question):
        odds = []
        for i in range(0, len(rows), inference_batch):
            prompts, memory = model_input(rows[i:i + inference_batch], question, "addressed", device)
            batch = encode(tokenizer, prompts).to(device)
            forecast = bridge.logits(model, batch.input_ids, memory, attention_mask=batch.attention_mask,
                                     position_ids=batch.position_ids, merged_residual_dtype=merged_residual_dtype)
            odds.extend(forecast[:, columns].diff(dim=1).flatten().double().tolist())
        return odds

    reports = evaluate(read, started)
    seconds = monotonic() - started
    assert seconds <= cap and all(not parameter.requires_grad for parameter in model.parameters())
    signal.alarm(0)
    hardware = ({"gpu": torch.cuda.get_device_name(device), "cuda": torch.version.cuda} if device.type == "cuda" else
                {"system": platform.system(), "architecture": platform.machine()})
    return {"model": MODEL, "revision": REVISION, "files": FILES, **hardware,
            "device": device.type, "precision": "float32", "pytorch": torch.__version__,
            "transformers": transformers.__version__, "seconds": seconds, "reports": reports}


def measure(checkpoint, fixture, weights, device):
    calibration = examples(fixture["train"])
    neutral = [row for row in calibration if row[2] == 8]

    def evaluate(read, started):
        reports = []
        for j, question in enumerate(QUESTIONS, 1):
            anchor = read(neutral, question)
            fitted = read(calibration, question)
            groups = [{revision: read(examples(group["profiles"], revision), question)
                       for revision in ("clean", "dirty", "restored")} for group in fixture["held"]]
            reports.append({"anchor": anchor, "calibration": fitted, "scales": scales(fitted, teacher(calibration), anchor),
                            "groups": groups})
            print(f"{device.type}: wording {j} completed at {monotonic() - started:.1f}s", file=sys.stderr, flush=True)
        return reports

    cap = CAP_SECONDS if device.type == "cuda" else CPU_CAP_SECONDS
    return frozen_readout(checkpoint, weights, device, cap, evaluate)


def score(record, fixture):
    assert (record["model"], record["revision"], record["files"]) == (MODEL, REVISION, FILES)
    assert (record["precision"], record["transformers"]) == ("float32", "5.14.0")
    if record["run"] == "149":
        assert (record["system"], record["architecture"], record["device"]) == ("Darwin", "arm64", "cpu")
        assert 0 < record["seconds"] <= CPU_CAP_SECONDS
    else:
        assert record["run"] == "148" and (record["gpu"], record["device"]) == ("NVIDIA GB10", "cuda")
        assert 0 < record["seconds"] <= CAP_SECONDS
    train = teacher(examples(fixture["train"]))
    rows = []
    for question, report in zip(QUESTIONS, record["reports"], strict=True):
        anchor = report["anchor"]
        fitted = scales(report["calibration"], train, anchor)
        assert all(isclose(a, b, abs_tol=1e-12) for name, values in fitted.items()
                   for a, b in zip(values, report["scales"][name], strict=True))
        for group, raw in zip(fixture["held"], report["groups"], strict=True):
            direct = teacher(examples(group["profiles"]))
            direction = (teacher(examples(group["profiles"], "dirty")) - direct).sign()
            excess, repair = {}, {}
            for name, coefficients in report["scales"].items():
                clean, dirty, restored = (probabilities(raw[revision], anchor, coefficients)
                                            for revision in ("clean", "dirty", "restored"))
                excess[name] = (2 * (clean - direct).square()).mean().item()
                repair[name] = {"minSignedChange": ((dirty - clean) * direction).min().item(),
                                "restoreError": (clean - restored).abs().max().item()}
            gain = excess["common"] - excess["byCue"]
            passed = (excess["byCue"] <= 0.02 and gain >= -0.002 and repair["byCue"]["minSignedChange"] >= 0.001
                      and repair["byCue"]["restoreError"] <= 1e-6)
            rows.append({"wording": question, "n": group["n"], "excessBrier": excess, "repairs": repair,
                         "gainVsCommon": gain, "passCondition": passed})
    median_gain = median(row["gainVsCommon"] for row in rows)
    return {"rows": rows, "medianGain": median_gain,
            "keep": median_gain >= 0.003 and all(row["passCondition"] for row in rows)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--parent-receipts", type=Path)
    parser.add_argument("--cpu-control", action="store_true")
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    fixture = json.loads(raw)
    digest = sha256(raw).hexdigest()
    assert fixture["schema"] == "rtm/m4-pair-lm-fixture/1"
    parent, binding, parent_digest = parent_record(digest)
    addressed = parent["stages"][1]["data"]["weights"]
    identity = {"fixtureDigest": digest, "parentDigest": parent_digest, "weightsDigest": addressed["sha256"]}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in identity.items())
        if record.get("status") == "incomplete":
            assert record["run"] == "148" and record["exitStatus"] != 0 and record["predictionBytes"] == 0
            return
    else:
        if not args.parent_receipts:
            parser.error("--parent-receipts is required with --checkpoint")
        assert read_receipts(args.parent_receipts, binding) == parent["stages"], "changed parent receipts"
        weights = load_weights(args.parent_receipts, addressed)
        device = torch.device("cpu" if args.cpu_control else "cuda:0")
        record = {"run": "149" if args.cpu_control else "148", **identity, **measure(args.checkpoint, fixture, weights, device)}
    verify_or_print({**record, "scores": score(record, fixture)}, args.verify)


if __name__ == "__main__":
    main()
