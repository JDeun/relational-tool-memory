import json
import platform
import sys

import torch

from qwen_bridge import LAYER, MODEL, REVISION, QwenBridge, load_checkpoint
from rtm_forward import forward as standalone_forward


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    data = json.load(sys.stdin)
    memories, errors = [], []
    for case in data["cases"]:
        readout = standalone_forward(case, data["constants"], data["shapes"], torch.device("cpu"))
        memory = readout["mE"] + readout["mR"]
        assert len(memory) == len(case["reference"]) == 64
        errors.append(max(abs(value - expected) for value, expected in zip(memory, case["reference"])))
        memories.append(torch.tensor(memory).unsqueeze(0))
    original, corrected, historical, recovered = memories
    assert max(errors) <= 1e-8
    assert torch.equal(original, historical) and torch.equal(corrected, recovered)
    assert not torch.equal(original, corrected)

    model, tokenizer = load_checkpoint()
    prefix = tokenizer("A logged tool result has been corrected. Does the tool usually succeed? Answer:",
                       add_special_tokens=False, return_tensors="pt").input_ids
    continuation = tokenizer(" yes", add_special_tokens=False, return_tensors="pt").input_ids
    assert continuation.shape == (1, 1)
    position = prefix.shape[1] - 1
    bridge = QwenBridge()
    rng = torch.Generator().manual_seed(47)
    direction = torch.randn(1024, 64, generator=rng)
    bridge.projection.copy_(direction * (0.12 / direction.norm()))

    def execute(tokens, memory=None, past=None):
        def inject(_layer, _args, hidden):
            hidden = hidden.clone()
            hidden[:, position] += bridge(hidden[:, position], memory)
            return hidden

        hook = model.model.layers[LAYER].register_forward_hook(inject) if memory is not None else None
        try:
            return model(tokens, past_key_values=past, use_cache=True, logits_to_keep=1)
        finally:
            if hook is not None:
                hook.remove()

    def gap(first, second):
        return (first.logits - second.logits).abs().max().item()

    before, after, old_restored, new_restored = [execute(prefix, memory) for memory in memories]
    combined = execute(torch.cat((prefix, continuation), dim=1), corrected)
    fresh = execute(continuation, past=after.past_key_values)
    stale = execute(continuation, past=before.past_key_values)
    stats = {"original_replay_max_logit_difference": gap(before, old_restored),
             "corrected_replay_max_logit_difference": gap(after, new_restored),
             "corrected_prefix_max_logit_difference": gap(before, after),
             "fresh_cache_max_logit_error": gap(fresh, combined),
             "stale_cache_max_logit_error": gap(stale, combined),
             "stale_vs_fresh_max_logit_difference": gap(stale, fresh)}
    assert stats["original_replay_max_logit_difference"] == stats["corrected_replay_max_logit_difference"] == 0
    assert stats["fresh_cache_max_logit_error"] <= 1e-4
    assert stats["stale_vs_fresh_max_logit_difference"] > 0
    print(json.dumps({"model": MODEL, "revision": REVISION, "torch": torch.__version__,
                      "platform": f"{platform.system()} {platform.machine()}", "forward_calls": 7,
                      "node_to_pytorch_memory_max_error": max(errors),
                      "corrected_memory_max_difference": (original - corrected).abs().max().item(), **stats}))


if __name__ == "__main__":
    main()
