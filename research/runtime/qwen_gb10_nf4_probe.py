import argparse
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
import platform
import signal
import sys
from time import monotonic

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION
from qwen_joint_pair import BATCH, examples, parent_record, teacher
from qwen_joint_triple_text_control import FIXED_DENOMINATOR, render_training
from qwen_physical_lora import RANK, encode, logits


CAP = 300
PACKAGES = {"transformers": "5.14.0", "bitsandbytes": "0.50.2", "accelerate": "1.13.0"}
DEVICE = torch.device("cuda:0")
LAYER = f"model.language_model.layers.{AFTER_LAYER}.self_attn.o_proj"


def load_backbone(checkpoint, *, nf4):
    import accelerate
    import bitsandbytes as bnb
    import transformers
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    versions = {module.__name__: module.__version__ for module in (transformers, bnb, accelerate)}
    assert versions == PACKAGES, versions
    assert (platform.system(), platform.machine()) == ("Linux", "aarch64")
    assert torch.cuda.get_device_name(DEVICE) == "NVIDIA GB10"
    assert torch.cuda.get_device_capability(DEVICE) == (12, 1)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    for name, expected in FILES.items():
        with (checkpoint / name).open("rb") as file:
            assert file_digest(file, "sha256").hexdigest() == expected, name
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    answer = [tokenizer(word, add_special_tokens=False).input_ids for word in (" no", " yes")]
    assert all(len(ids) == 1 for ids in answer) and answer[0] != answer[1]
    answer_ids = [ids[0] for ids in answer]
    options = {}
    if nf4:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True,
        device_map={"": 0}, **options,
    )
    assert not any(loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")), loading
    assert all(key.startswith("mtp.") for key in loading["unexpected_keys"]), loading
    model.eval().requires_grad_(False)
    assert all(parameter.device == DEVICE for parameter in model.parameters())
    projection = model.get_submodule(LAYER)
    count = sum(isinstance(module, bnb.nn.Linear4bit) for module in model.modules())
    if nf4:
        assert isinstance(projection, bnb.nn.Linear4bit) and count > 0
        quant = projection.weight.quant_state
        assert quant.quant_type == "nf4" and quant.state2 is not None
        assert projection.weight.dtype == torch.uint8 and projection.compute_dtype == torch.bfloat16
    else:
        assert isinstance(projection, nn.Linear) and count == 0 and projection.weight.dtype == torch.bfloat16
    hardware = {"system": platform.system(), "architecture": platform.machine(),
                "gpu": torch.cuda.get_device_name(DEVICE), "computeCapability": list(torch.cuda.get_device_capability(DEVICE)),
                "pytorch": torch.__version__, "cuda": torch.version.cuda, "packages": versions,
                "quantizedLinearCount": count, "quantType": "nf4" if nf4 else None, "doubleQuant": nf4,
                "storageDtype": str(projection.weight.dtype), "computeDtype": "torch.bfloat16"}
    return model, tokenizer, answer_ids, projection, hardware


def training_batch(tokenizer, rows):
    prompts = [render_training(row[:3], fixed=True) for row in rows]
    batch = encode(tokenizer, prompts).to(DEVICE)
    expected = teacher(rows).to(device=DEVICE, dtype=torch.float32)
    return batch, torch.stack((1 - expected, expected), dim=1)


def lora_for(projection):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12601)
        down = nn.Linear(projection.in_features, RANK, bias=False)
        up = nn.Linear(RANK, projection.out_features, bias=False)
        nn.init.zeros_(up.weight)
    down.to(DEVICE)
    up.to(DEVICE)
    parameters = (down.weight, up.weight)
    optimizer = torch.optim.Adam(parameters, lr=0.002)

    def apply(_layer, args, output):
        return output + up(down(args[0].float())).to(output.dtype)

    return apply, parameters, optimizer


def run(checkpoint, rows):
    model, tokenizer, answer_ids, projection, hardware = load_backbone(checkpoint, nf4=True)
    batch, targets = training_batch(tokenizer, rows)
    apply, parameters, optimizer = lora_for(projection)

    def read():
        return logits(model, batch)[:, answer_ids].float()

    with torch.no_grad():
        base = read()
    losses = []
    norms = []
    with projection.register_forward_hook(apply):
        with torch.no_grad():
            initial = (read() - base).abs().max().item()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(read(), targets)
            loss.backward()
            losses.append(loss.item())
            norms.append([parameter.grad.norm().item() for parameter in parameters])
            optimizer.step()
        with torch.no_grad():
            changed = (read() - base).abs().max().item()
    return {**hardware,
            "baseFrozen": all(not p.requires_grad and p.grad is None for p in model.parameters()),
            "rank": RANK, "trainableParameters": sum(p.numel() for p in parameters),
            "inputTokens": batch.attention_mask.sum().item(), "paddedTokens": batch.input_ids.numel(),
            "initialMaxLogitDifference": initial, "finalMaxLogitDifference": changed,
            "losses": losses, "gradientNorms": norms, "peakAllocatedBytes": torch.cuda.max_memory_allocated(DEVICE),
            "peakReservedBytes": torch.cuda.max_memory_reserved(DEVICE)}


def validate(record, identity):
    assert all(record[key] == value for key, value in identity.items())
    assert (record["system"], record["architecture"], record["gpu"], record["computeCapability"]) == (
        "Linux", "aarch64", "NVIDIA GB10", [12, 1])
    assert record["packages"] == PACKAGES
    assert (record["quantType"], record["doubleQuant"], record["storageDtype"], record["computeDtype"]) == (
        "nf4", True, "torch.uint8", "torch.bfloat16")
    assert record["quantizedLinearCount"] > 0 and record["baseFrozen"] is True
    assert (record["rank"], record["trainableParameters"]) == (21, 64512)
    assert 0 < record["inputTokens"] <= record["paddedTokens"]
    assert record["initialMaxLogitDifference"] == 0
    assert 0 < record["finalMaxLogitDifference"] < float("inf")
    assert len(record["losses"]) == 2 and all(isfinite(value) for value in record["losses"])
    (down_first, up_first), (down_second, up_second) = record["gradientNorms"]
    assert down_first == 0 and all(0 < value < float("inf") for value in (up_first, down_second, up_second))
    assert 0 < record["peakAllocatedBytes"] <= record["peakReservedBytes"]
    assert 0 < record["seconds"] <= CAP


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read()
    fixture = json.loads(raw)
    assert fixture["schema"] == "rtm/m4-pair-lm-fixture/1"
    digest = sha256(raw).hexdigest()
    _, _, parent = parent_record(digest)
    rows = examples(fixture["train"])[:BATCH]
    assert len(rows) == 6 and FIXED_DENOMINATOR == 144144
    identity = {"run": "164", "model": MODEL, "revision": REVISION, "files": FILES,
                "trainingFixtureDigest": digest, "parentDigest": parent, "layer": LAYER,
                "batch": len(rows), "textDenominator": FIXED_DENOMINATOR}
    if args.verify:
        validate(json.loads(args.verify.read_text()), identity)
        return
    started = monotonic()
    signal.alarm(CAP)
    record = {**identity, **run(args.checkpoint, rows), "seconds": monotonic() - started}
    signal.alarm(0)
    validate(record, identity)
    print(json.dumps(record, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
