import argparse
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
import platform
import signal
from time import monotonic

from qwen35_checkpoint import AFTER_LAYER, FILES, KV_LAYERS, MODEL, REVISION, load_checkpoint

LIMIT = 2e-4
FRESH_GROUPS = {"fresh": {"kv", "linear"}, "kv_only": {"kv"}, "linear_only": {"linear"}, "stale": set()}


def checks(report):
    layers = report["cache_layer_differences"]
    errors = report["suffix_max_logit_errors"]
    assert len(layers) == 24 and errors.keys() == FRESH_GROUPS.keys()
    for index, fields in enumerate(layers):
        assert fields.keys() == ({"keys", "values"} if index in KV_LAYERS else {"conv", "recurrent"})
        assert all(isfinite(value) and value >= 0 for value in fields.values())
    assert all(len(pair) == 2 and all(isfinite(value) and value >= 0 for value in pair)
               for pair in errors.values())
    gradients = report["gradient_norms"]
    assert gradients.keys() == {"projection", "gate.weight", "gate.bias"}
    return {
        "fixed_checkpoint": report["model"] == MODEL and report["revision"] == REVISION and report["files"] == FILES,
        "fixed_execution": (report["device"], report["precision"], report["attention"], report["transformers"],
                            report["after_layer"]) == ("cpu", "float32", "eager", "5.14.0", AFTER_LAYER),
        "budget": report["forward_calls"] == 14 and report["backward_calls"] == 1,
        "disabled_exact": report["disabled_logits_max_difference"] == 0,
        "memory_access": report["memory_reads"] == 4,
        "frozen_backbone": report["frozen_backbone_without_gradients"],
        "nonzero_bridge_gradients": all(isfinite(value) and value > 0 for value in gradients.values()),
        "bounded_adapter": (report["adapter_parameters"] == 66625 and 0 < report["projection_norm"] <= 0.125
                            and len(report["residual_norms"]) == 4
                            and all(0 < norm <= 1 for norm in report["residual_norms"])),
        "changed_prediction": (isfinite(report["corrected_prefix_logits_max_difference"])
                               and report["corrected_prefix_logits_max_difference"] > 0),
        "unchanged_upstream_cache": all(max(fields.values()) == 0 for fields in layers[:AFTER_LAYER + 1]),
        "changed_downstream_kv": any(max(layers[i].values()) > 0 for i in KV_LAYERS if i > AFTER_LAYER),
        "changed_downstream_linear": any(max(layers[i].values()) > 0 for i in range(AFTER_LAYER + 1, 24)
                                         if i not in KV_LAYERS),
        "fresh_matches_full_replay": max(errors["fresh"]) <= LIMIT,
        "kv_only_differs": max(errors["kv_only"]) > LIMIT,
        "linear_only_differs": max(errors["linear_only"]) > LIMIT,
        "stale_differs": max(errors["stale"]) > LIMIT,
    }


def measure(checkpoint):
    import torch
    import transformers

    from qwen_bridge import QwenBridge

    torch.set_num_threads(4)
    model, tokenizer = load_checkpoint(checkpoint)
    signal.alarm(180)
    start = monotonic()
    first_parameter = next(model.parameters())

    prompt = "A compressed file was restored in full. Did the tool recover the input? Answer:"
    prefix = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    suffix = tokenizer(" yes.", add_special_tokens=False, return_tensors="pt").input_ids
    assert suffix.shape == (1, 2)
    decision = prefix.shape[1] - 1
    layer = model.model.language_model.layers[AFTER_LAYER]
    bridge = QwenBridge()
    initial = torch.randn(1024, 64, generator=torch.Generator().manual_seed(47))
    with torch.no_grad():
        bridge.projection.copy_(initial * (0.12 / initial.norm()))
    memory = torch.linspace(-1, 1, 64).unsqueeze(0)
    calls = 0
    reads = 0
    residual_norms = []

    def forward(tokens, read_memory=None, *, enabled=False, cache=False, past=None, keep=1):
        nonlocal calls

        def inject(_layer, _args, hidden):
            nonlocal reads
            if not enabled:
                return hidden
            memory_value = read_memory()
            reads += 1
            state = hidden[:, decision]
            delta = bridge(state, memory_value)
            residual_norms.append(delta.detach().norm().item())
            return torch.cat((hidden[:, :decision], (state + delta).unsqueeze(1), hidden[:, decision + 1:]), dim=1)

        calls += 1
        assert calls <= 14
        options = dict(use_cache=cache, past_key_values=past, logits_to_keep=keep)
        if read_memory is None:
            return model(tokens, **options)
        with layer.register_forward_hook(inject):
            return model(tokens, **options)

    def forbidden_read():
        raise AssertionError("disabled adapter accessed memory")

    def max_difference(first, second):
        assert first.shape == second.shape
        return (first - second).abs().max().item()

    with torch.no_grad():
        baseline = forward(prefix)
        disabled = forward(prefix, forbidden_read)
        old = forward(prefix, lambda: memory, enabled=True, cache=True)
        corrected = forward(prefix, lambda: -memory, enabled=True, cache=True)
        full = forward(torch.cat((prefix, suffix), dim=1), lambda: -memory, enabled=True, keep=2)
        before = old.past_key_values
        after = corrected.past_key_values
        assert len(before.layers) == len(after.layers) == 24
        layers = []
        for i, (a, b) in enumerate(zip(before.layers, after.layers, strict=True)):
            if i in KV_LAYERS:
                layers.append({"keys": max_difference(a.keys, b.keys), "values": max_difference(a.values, b.values)})
            else:
                assert a.conv_states.keys() == b.conv_states.keys() == {0}
                assert a.recurrent_states.keys() == b.recurrent_states.keys() == {0}
                layers.append({"conv": max_difference(a.conv_states[0], b.conv_states[0]),
                               "recurrent": max_difference(a.recurrent_states[0], b.recurrent_states[0])})

        errors = {}
        for name, fresh_groups in FRESH_GROUPS.items():
            mixed = deepcopy(before)
            for i in range(24):
                group = "kv" if i in KV_LAYERS else "linear"
                if group in fresh_groups:
                    mixed.layers[i] = deepcopy(after.layers[i])
            assert mixed.get_seq_length() == prefix.shape[1]
            errors[name] = []
            for i in range(2):
                step = forward(suffix[:, i:i + 1], cache=True, past=mixed)
                mixed = step.past_key_values
                assert mixed.get_seq_length() == prefix.shape[1] + i + 1
                errors[name].append(max_difference(step.logits[:, 0], full.logits[:, i]))
        assert before.get_seq_length() == after.get_seq_length() == prefix.shape[1]

    active = forward(prefix, lambda: -memory, enabled=True)
    loss = torch.nn.functional.cross_entropy(active.logits[:, -1], suffix[:, 0])
    loss.backward()
    assert monotonic() - start <= 180
    signal.alarm(0)
    gradients = {}
    for name, parameter in bridge.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        gradients[name] = parameter.grad.norm().item()
    return {
        "run": "131", "model": MODEL, "revision": REVISION, "files": FILES,
        "platform": f"{platform.system()} {platform.machine()}", "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": first_parameter.device.type, "precision": str(first_parameter.dtype).removeprefix("torch."),
        "attention": model.config.text_config._attn_implementation, "after_layer": AFTER_LAYER,
        "prefix_tokens": prefix.shape[1], "suffix_token_ids": suffix.flatten().tolist(),
        "adapter_parameters": sum(parameter.numel() for parameter in bridge.parameters()),
        "projection_norm": bridge.projection.norm().item(), "residual_norms": residual_norms,
        "frozen_backbone_without_gradients": all(parameter.grad is None for parameter in model.parameters()),
        "forward_calls": calls, "backward_calls": 1, "memory_reads": reads,
        "disabled_logits_max_difference": max_difference(baseline.logits, disabled.logits),
        "corrected_prefix_logits_max_difference": max_difference(old.logits, corrected.logits),
        "cache_layer_differences": layers, "suffix_max_logit_errors": errors,
        "gradient_norms": gradients, "probe_nll": loss.item(),
    }


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        report = json.loads(args.verify.read_text())
        replayed = checks(report)
        assert report["run"] == "131" and report["checks"] == replayed
        assert report["passed"] == all(replayed.values())
    else:
        report = measure(args.checkpoint)
        report["checks"] = checks(report)
        report["passed"] = all(report["checks"].values())
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
