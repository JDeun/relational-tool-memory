import argparse
import json
from pathlib import Path

import torch
import transformers

from qwen35_checkpoint import AFTER_LAYER, FILES, MODEL, REVISION, load_checkpoint
from qwen_bridge import QwenBridge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda:0")
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model, tokenizer = load_checkpoint(args.checkpoint)
    model.to(device=device, dtype=torch.bfloat16)
    bridge = QwenBridge(f"model.language_model.layers.{AFTER_LAYER}").to(device)
    prompt = "A compressed file was restored in full. Did the tool recover the input? Answer:"
    tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    target = tokenizer(" yes", add_special_tokens=False, return_tensors="pt").input_ids.to(device).flatten()
    assert target.shape == (1,)
    empty = torch.zeros((1, 64), device=device)
    memory = torch.linspace(-1, 1, 64, device=device).unsqueeze(0)

    with torch.no_grad():
        baseline = model(tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
        disabled = bridge.logits(model, tokens, empty)
        assert torch.equal(baseline, disabled)
        initial = torch.randn(1024, 64, generator=torch.Generator().manual_seed(47))
        bridge.projection.copy_(initial * (0.12 / initial.norm()))

    active = bridge.logits(model, tokens, memory)
    assert active.device == device and next(model.parameters()).dtype == torch.bfloat16
    assert all(parameter.dtype == torch.float32 for parameter in bridge.parameters())
    change = (active.detach().float() - baseline.float()).abs().max().item()
    assert change > 0 and torch.isfinite(active).all()
    loss = torch.nn.functional.cross_entropy(active.float(), target)
    loss.backward()
    torch.cuda.synchronize(device)
    gradients = {}
    for name, parameter in bridge.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        gradients[name] = parameter.grad.norm().item()
        assert gradients[name] > 0
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())

    print(json.dumps({
        "model": MODEL, "revision": REVISION, "files": FILES,
        "device": str(device), "gpu": torch.cuda.get_device_name(device),
        "pytorch": torch.__version__, "transformers": transformers.__version__,
        "backboneDtype": "bfloat16", "adapterDtype": "float32", "afterLayer": AFTER_LAYER,
        "adapterParameters": sum(p.numel() for p in bridge.parameters()),
        "disabledLogitMaxDifference": (baseline - disabled).abs().max().item(),
        "activeLogitMaxDifference": change, "gradientNorms": gradients, "nll": loss.item(),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
