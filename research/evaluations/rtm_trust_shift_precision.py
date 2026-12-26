"""High precision for the last Qwen block only. No changes to the source model."""

from copy import deepcopy
from unittest.mock import patch

import torch
from torch.nn import functional as F


class Norm(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.register_buffer("weight", original.weight.detach().double())
        self.eps = original.eps

    def forward(self, x):
        return (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
            * (1 + self.weight)
        )


class Final(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        layer = self.block = deepcopy(original).double()
        for mod, fields in (
            (layer, ("input_layernorm", "post_attention_layernorm")),
            (layer.self_attn, ("q_norm", "k_norm")),
        ):
            for name in fields:
                setattr(mod, name, Norm(getattr(mod, name)))
        self.copies = 1

    def forward(self, hidden_states, **kw):
        # Run the identical prompt once before broadcasting to separate last-layer writes.
        assert hidden_states.shape[0] == 1 and kw.get("past_key_values") is None
        h = hidden_states.double().expand(self.copies, -1, -1)
        kw["position_embeddings"] = tuple(z.double() for z in kw["position_embeddings"])
        if kw.get("attention_mask") is not None:
            kw["attention_mask"] = kw["attention_mask"].double()
        softmax = F.softmax

        def precise(x, dim=None, **kwargs):
            assert x.dtype == torch.float64 and kwargs["dtype"] == torch.float32
            return softmax(x, dim=dim, dtype=torch.float64)

        # The pinned eager implementation otherwise forces softmax to float32.
        with patch.object(F, "softmax", precise):
            return self.block(h, **kw)


@torch.no_grad()
def forward(net, block, norm, prompt, n):
    text = net.model.model.language_model
    old_layer, old_norm = text.layers[-1], text.norm
    ids = net.tokenizer(prompt, return_tensors="pt").input_ids
    try:
        block.copies = n
        text.layers[-1], text.norm = block, norm
        h = text(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        return h @ net.head.double().T
    finally:
        text.layers[-1], text.norm = old_layer, old_norm
        block.copies = 1
