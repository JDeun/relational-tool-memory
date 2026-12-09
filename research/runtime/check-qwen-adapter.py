import argparse
import json
import platform

import torch
import transformers
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM


MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
LAYER = 13
PROMPT = "A compressed file was restored in full. Did the tool recover the input? Answer:"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Check wiring with random weights and fixed token IDs.")
    synthetic = parser.parse_args().synthetic
    torch.set_num_threads(4)
    if synthetic:
        config = Qwen3Config(vocab_size=151936, hidden_size=1024, intermediate_size=3072,
                             num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                             head_dim=128, max_position_embeddings=32768, tie_word_embeddings=True,
                             rope_theta=1000000, rms_norm_eps=1e-6, attn_implementation="eager")
        with torch.random.fork_rng():
            torch.manual_seed(2026)
            model = Qwen3ForCausalLM(config)
        prefix = torch.arange(10, 28).unsqueeze(0)
        next_token = torch.tensor([[114]])
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager",
            use_safetensors=True, token=False,
        )
        prefix = tokenizer(PROMPT, add_special_tokens=False, return_tensors="pt").input_ids
        next_token = tokenizer(" yes", add_special_tokens=False, return_tensors="pt").input_ids

    model.eval().requires_grad_(False)
    assert (model.config.hidden_size, len(model.model.layers), model.config.vocab_size) == (1024, 28, 151936)
    assert next(model.parameters()).device.type == "cpu"
    assert 1 < prefix.shape[1] < 64 and next_token.shape == (1, 1)
    decision = prefix.shape[1] - 1
    layer = model.model.layers[LAYER]

    rng = torch.Generator().manual_seed(47)
    initial = torch.randn(1024, 64, generator=rng)
    projection = nn.Parameter(initial * (0.12 / initial.norm()))
    gate = nn.Linear(1088, 1)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    parameters = {"projection": projection, "gate_weight": gate.weight, "gate_bias": gate.bias}
    size = sum(param.numel() for param in parameters.values())
    assert size == 66625 and projection.norm().item() <= 1 / 8
    memory = torch.linspace(-1, 1, 64).unsqueeze(0)
    calls = 0
    memory_reads = 0
    residual_norms = []

    def forward(tokens, read_memory=None, *, enabled=False, cache=False, past=None):
        nonlocal calls

        def inject(_layer, _args, hidden):
            nonlocal memory_reads
            if not enabled:
                return hidden
            original = hidden[:, decision, :]
            signal = read_memory()
            memory_reads += 1
            delta = torch.sigmoid(gate(torch.cat((original, signal), dim=-1))) * (signal @ projection.T)
            residual_norms.append(delta.detach().norm().item())
            replacement = torch.cat((hidden[:, :decision], (original + delta).unsqueeze(1), hidden[:, decision + 1:]), dim=1)
            assert torch.equal(replacement[:, :decision], hidden[:, :decision])
            assert torch.equal(replacement[:, decision + 1:], hidden[:, decision + 1:])
            return replacement

        hook = layer.register_forward_hook(inject) if read_memory is not None else None
        calls += 1
        assert calls <= 12
        try:
            return model(tokens, use_cache=cache, past_key_values=past, logits_to_keep=1)
        finally:
            if hook is not None:
                hook.remove()

    def forbidden_read():
        raise AssertionError("disabled adapter accessed memory")

    def max_difference(first, second):
        return (first - second).abs().max().item()

    with torch.no_grad():
        baseline = forward(prefix)
        disabled = forward(prefix, forbidden_read)
        disabled_exact = torch.equal(baseline.logits, disabled.logits)
        old = forward(prefix, lambda: memory, enabled=True, cache=True)
        corrected = forward(prefix, lambda: -memory, enabled=True, cache=True)
        recomputed = forward(torch.cat((prefix, next_token), dim=1), lambda: -memory, enabled=True)
        stale = forward(next_token, cache=True, past=old.past_key_values)
        restored = forward(next_token, cache=True, past=corrected.past_key_values)
        fresh_error = max_difference(restored.logits, recomputed.logits)
        stale_error = max_difference(stale.logits, recomputed.logits)
        prediction_change = max_difference(old.logits, corrected.logits)

    train_graph = forward(prefix, lambda: -memory, enabled=True)
    loss = nn.functional.cross_entropy(train_graph.logits[:, -1], next_token.flatten())
    loss.backward()
    assert all(param.grad is not None for param in parameters.values())
    gradients = {name: param.grad.norm().item() for name, param in parameters.items()}
    backbone_frozen = all(param.grad is None for param in model.parameters())
    checks = {
        "disabled_exact": disabled_exact,
        "frozen_backbone_without_gradients": backbone_frozen,
        "expected_memory_reads": memory_reads == 4,
        "residual_within_bound": all(0 < norm <= 1 for norm in residual_norms),
        "memory_changes_prediction": prediction_change > 0,
        "fresh_cache_matches_full_replay": fresh_error <= 1e-4,
        "stale_cache_differs": stale_error > 1e-4,
        "finite_nonzero_bridge_gradients": all(
            torch.isfinite(param.grad).all().item() and gradients[name] > 0
            for name, param in parameters.items()
        ),
    }
    print(json.dumps({
        "run": "037-synthetic-smoke" if synthetic else "037", "model": MODEL,
        "revision": None if synthetic else REVISION,
        "weight_source": "random initialization" if synthetic else "pretrained checkpoint",
        "platform": f"{platform.system()} {platform.machine()}", "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "device": "cpu", "precision": "float32", "attention": "eager", "after_layer": LAYER,
        "prefix_tokens": prefix.shape[1], "next_token_id": next_token.item(), "adapter_parameters": size,
        "forward_calls": calls, "backward_calls": 1, "memory_reads": memory_reads,
        "disabled_logits_max_difference": max_difference(baseline.logits, disabled.logits),
        "corrected_prefix_logits_max_difference": prediction_change,
        "fresh_cache_logits_max_error": fresh_error, "stale_cache_logits_max_error": stale_error,
        "projection_norm": projection.norm().item(), "residual_norms": residual_norms,
        "gradient_norms": gradients, "probe_nll": loss.item(), "checks": checks,
        "passed": all(checks.values()),
    }, indent=2))
    assert all(checks.values()), checks


if __name__ == "__main__":
    main()
