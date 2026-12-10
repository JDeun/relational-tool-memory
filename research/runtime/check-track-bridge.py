import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from qwen35_checkpoint import AFTER_LAYER, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    fixture = sys.stdin.buffer.read()
    data = json.loads(fixture)
    assert set(data) == {"A", "B"}
    model, tokenizer = load_checkpoint(args.checkpoint)
    bridge = QwenBridge(f"model.language_model.layers.{AFTER_LAYER}")
    prompt = tokenizer("Will the tool call fail? Answer:", return_tensors="pt",
                       add_special_tokens=False).input_ids
    weights = torch.randn((1024, 64), generator=torch.Generator().manual_seed(47))
    cases = {}
    with torch.no_grad():
        bridge.projection.copy_(weights * (0.12 / weights.norm()))
        base = model(prompt, use_cache=False, logits_to_keep=1).logits[:, -1]
        disabled = bridge.logits(model, prompt, torch.zeros((1, 64)))
        assert torch.equal(base, disabled)
        for track, rows in data.items():
            assert len(rows) == 3 and all(len(row["experience"]) == len(row["relation"]) == 32 for row in rows)
            inputs = torch.tensor([row["experience"] + row["relation"] for row in rows])
            assert torch.isfinite(inputs).all()
            output = bridge.logits(model, prompt.repeat(3, 1), inputs)
            delta = (inputs[1] - inputs[2]).abs()
            cases[track] = {"experienceCorrectionChange": delta[:32].max().item(),
                            "relationCorrectionChange": delta[32:].max().item(),
                            "memoryReturnError": (inputs[0] - inputs[2]).abs().max().item(),
                            "logitCorrectionChange": (output[1] - output[2]).abs().max().item(),
                            "logitReturnError": (output[0] - output[2]).abs().max().item()}
    for row in cases.values():
        assert row["experienceCorrectionChange"] > 0 and row["relationCorrectionChange"] > 0
        assert row["memoryReturnError"] == 0 and row["logitReturnError"] <= 1e-6
        assert row["logitCorrectionChange"] > 0
    print(json.dumps({"model": MODEL, "revision": REVISION, "device": "cpu",
                      "fixtureSha256": sha256(fixture).hexdigest(), "initialWeights": 11,
                      "projectionSeed": 47, "disabledError": (base - disabled).abs().max().item(),
                      "cases": cases}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
