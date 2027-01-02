"""Full layer-17 states for two institutions sharing four reports per slot."""

import numpy as np
import torch
from torch import nn


def _pack(inputs, index):
    """Keep a single input for each (question, language, report) tuple."""
    if (
        inputs.ndim != 4
        or inputs.shape[:3] != (2, 64, 4)
        or inputs.dtype != torch.float32
        or index.shape != (64, 4, 2)
        or index.dtype != torch.long
    ):
        raise ValueError("Expected FP32 endpoint pairs and long report IDs")
    index = index.to(inputs.device)
    ids = torch.arange(4, device=inputs.device).repeat_interleave(2)
    if not torch.equal(index.reshape(64, 8).sort(1).values, ids.expand(64, 8)):
        raise ValueError("Each slot must use each report twice")
    slot = torch.arange(64, device=inputs.device)
    endpoints = (index.permute(2, 0, 1) + 4 * slot[:, None]).contiguous()
    order = endpoints.flatten().argsort()
    pairs = inputs.detach().reshape(512, -1)
    unique = pairs.index_select(0, order[::2])
    if not torch.equal(unique.index_select(0, endpoints.flatten()), pairs):
        raise ValueError("One report has inconsistent input states")
    return unique, endpoints.view(2, 16, 16)


def _coefficients(heads, width, device):
    weights, biases = [], []
    for key in ("shared", "direct", "post"):
        loc, sd, w, b = (
            np.asarray(heads[f"{key}_{suffix}"], dtype=np.float64)
            for suffix in ("loc", "sd", "w", "bias")
        )
        if (
            any(x.shape != (2, width) for x in (loc, sd, w))
            or b.shape != (2,)
            or (sd <= 0).any()
        ):
            raise ValueError(f"Invalid {key} head")
        a = w / sd
        weights.append(a[:, None, :])
        biases.append((b - (loc * a).sum(-1))[:, None])
    return tuple(
        torch.as_tensor(np.stack(parts), device=device, dtype=torch.float32)
        for parts in (weights, biases)
    )


class RoutedReader(nn.Module):
    """Route fresh FFN outputs with one source sign per institution and context."""

    def __init__(self, block, inputs, heads, gemma: bool, index):
        super().__init__()
        self.mlp = block.mlp
        self.norm = (
            block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
        )
        self.post = block.post_feedforward_layernorm if gemma else nn.Identity()
        unique, endpoints = _pack(inputs, index)
        weights, biases = _coefficients(heads, inputs.shape[-1], inputs.device)
        # Index by source, context, then the four slots times four edges.
        rows = torch.arange(512, device=inputs.device).view(2, 16, 16)
        self.register_buffer("reports", unique, persistent=False)
        self.register_buffer("endpoints", endpoints, persistent=False)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("weights", weights, persistent=False)
        self.register_buffer("biases", biases, persistent=False)

    def _shared(self, pair, mean):
        gate = self.mlp.act_fn(self.mlp.gate_proj(self.norm(mean)))
        # Only the gate depends on the partner before the elementwise product.
        up = self.mlp.up_proj(self.norm(self.reports))
        up = up.index_select(0, self.endpoints.flatten()).view(2, 256, -1)
        delta = self.mlp.down_proj((gate * up).reshape(512, -1))
        return pair + self.post(delta)

    def forward(self, arm, sign):
        if (
            sign.shape != (32,)
            or sign.dtype != torch.int8
            or sign.device != self.reports.device
        ):
            raise ValueError("Expected 32 int8 signs on the input device")
        if arm in (0, 1):
            pair = self.reports.index_select(0, self.endpoints.flatten())
            mean = pair.view(2, 256, -1).mean(0)
            if arm == 0:
                state = self._shared(pair, mean)
            else:
                state = mean + self.post(self.mlp(self.norm(mean)))
            head = 0
        elif arm in (2, 3, 4):
            state = self.reports
            if arm != 2:
                state = state + self.post(self.mlp(self.norm(state)))
            head = {2: 1, 3: 2, 4: 0}[arm]
        else:
            raise ValueError("Unknown reader")

        # Slots alternate languages. Compute each score before tenant expansion.
        slots = state.reshape(-1, 2, 4, state.shape[-1])
        y = (slots * self.weights[head]).sum(-1) + self.biases[head]
        if arm == 1:
            state = state.repeat(2, 1)
            y = y.flatten().repeat(2)
        else:
            rows = self.rows if arm == 0 else self.endpoints
            take = torch.where(sign.view(2, 16, 1) < 0, rows[1], rows[0]).flatten()
            state = state.index_select(0, take)
            y = y.flatten().index_select(0, take)
        scores = y.view(2, 64, 4)
        return state.view(2, 64, 4, -1), scores, scores > 0
