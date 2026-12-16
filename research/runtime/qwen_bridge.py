import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

MODEL = "Qwen/Qwen3-0.6B-Base"
REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
LAYER = 13
LAYER_PATH = f"model.layers.{LAYER}"
PROJECTION_CAP = 1 / 8
HYPOTHESIS_MASS = 16 / 16.25
HYPOTHESIS_MASKS = slice(16, 32)


def load_checkpoint(*, device="cpu", dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, token=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=dtype, attn_implementation="eager",
        use_safetensors=True, token=False,
    ).eval().requires_grad_(False).to(device)
    return model, tokenizer


class QwenBridge(nn.Module):
    def __init__(self, layer_path=LAYER_PATH, *, hidden_size=1024):
        super().__init__()
        self.layer_path = layer_path
        self.projection = nn.Parameter(torch.zeros(hidden_size, 64))
        self.gate = nn.Linear(hidden_size + 64, 1)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.zero_()

    def forward(self, hidden, memory):
        gate = torch.sigmoid(self.gate(torch.cat((hidden, memory), dim=-1)))
        return gate * (memory @ self.projection.T)

    @torch.no_grad()
    def project(self):
        # Keep the FP32 product just inside the cap when the FP64 norm is at the boundary.
        limit = PROJECTION_CAP * (1 - 4 * torch.finfo(self.projection.dtype).eps)
        norm = self.projection.double().norm().item()
        self.projection.mul_(limit / max(limit, norm))
        assert self.projection.double().norm().item() <= PROJECTION_CAP

    def logits(self, model, input_ids, memory, *, attention_mask=None, position_ids=None, merged_residual_dtype=None):
        assert memory.shape == (input_ids.shape[0], 64)

        def inject(_layer, _args, hidden):
            final = hidden[:, -1]
            state = final.to(dtype=self.projection.dtype)
            adjusted = state + self(state, memory.to(dtype=state.dtype))
            if merged_residual_dtype is not None:
                adjusted = adjusted.to(dtype=merged_residual_dtype)
            adjusted = adjusted.to(dtype=final.dtype)
            return torch.cat((hidden[:, :-1], adjusted.unsqueeze(1)), dim=1)

        with model.get_submodule(self.layer_path).register_forward_hook(inject):
            return model(input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         use_cache=False, logits_to_keep=1).logits[:, -1]


def joint_hypothesis_bridge(original):
    bridge = deepcopy(original)
    hidden_size = original.projection.shape[0]
    columns = slice(hidden_size + HYPOTHESIS_MASKS.start, hidden_size + HYPOTHESIS_MASKS.stop)
    previous = slice(hidden_size + 32, hidden_size + 34)
    with torch.no_grad():
        # The target is bit zero, so even and odd masks use the two calibrated outcome columns.
        bridge.projection[:, HYPOTHESIS_MASKS] = original.projection[:, 32:34].repeat(1, 8) * (HYPOTHESIS_MASS / 2)
        bridge.projection[:, 32:34] = 0
        bridge.gate.weight[:, columns] = original.gate.weight[:, previous].repeat(1, 8) * (HYPOTHESIS_MASS / 2)
        bridge.gate.weight[:, previous] = 0
    return bridge.eval().requires_grad_(False)


def joint_hypothesis_vectors(distributions, cue):
    vectors = distributions.new_zeros((len(distributions), 64), dtype=torch.float32)
    vectors[:, 0], vectors[:, 1:5], vectors[:, 57] = cue, .5, HYPOTHESIS_MASS
    vectors[:, HYPOTHESIS_MASKS] = distributions
    return vectors


def fit_memory_bridge(model, prefix, answer_ids, memory, labels, batch_size, *, full_vocab=False, layer_path=LAYER_PATH):
    assert len(memory) == len(labels) and len(memory) % batch_size == 0
    bridge = QwenBridge(layer_path).to(prefix.device)
    parameters = sum(p.numel() for p in bridge.parameters() if p.requires_grad)
    assert parameters == 66625
    optimizer = torch.optim.Adam(bridge.parameters(), lr=0.002)
    targets = torch.tensor(answer_ids, device=labels.device)[labels] if full_vocab else labels
    trajectory = []
    for start in range(0, len(memory), batch_size):
        stop = start + batch_size
        optimizer.zero_grad(set_to_none=True)
        logits = bridge.logits(model, prefix.repeat(batch_size, 1), memory[start:stop])
        loss = cross_entropy(logits if full_vocab else logits[:, answer_ids], targets[start:stop])
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in bridge.parameters())
        optimizer.step()
        bridge.project()
        trajectory.append(loss.item())
    return bridge, {"parameters": parameters, "training_forwards": len(trajectory), "backwards": len(trajectory),
                    "train_loss": trajectory, "projection_norm": bridge.projection.double().norm().item()}


def fit_affine(logits, labels):
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    coeff = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([coeff], max_iter=32, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        scale = coeff[0].clamp(-4, 5).exp()
        loss = binary_cross_entropy_with_logits(x * scale + coeff[1], y) + 0.001 * coeff.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    scale, bias = coeff[0].clamp(-4, 5).exp().item(), coeff[1].item()
    assert math.isfinite(scale) and scale > 0 and math.isfinite(bias)
    return {"scale": scale, "bias": bias}
