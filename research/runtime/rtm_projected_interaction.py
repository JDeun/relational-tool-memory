"""Exact frozen-prefix interaction readout for the Qwen FP64 last block."""

import torch


class ProjectedInteraction:
    """Build once per frozen reader. Rebuild for any prefix or parameter change.

    The post-attention residual is r + cD. The diagonal part of Qwen RMSNorm
    and the bias-free up/gate maps are linear before the row-wise RMS scaling.
    Only their projections of the 17 fixed rows are cached. The nonlinear
    activation and final residual path are evaluated on every live write.
    """

    @torch.no_grad()
    def __init__(self, reader):
        self.attention = reader.base
        self.head = reader.head
        self.scale = reader.scale[False]
        a = self.attention
        block = a.last.block
        self.mlp = block.mlp
        norm = block.post_attention_layernorm
        d = a.dictionary
        if (
            d.ndim != 2
            or d.shape[0] != 16
            or a.r.shape != (1, d.size(1))
            or d.dtype != torch.float64
            or self.scale <= 0
            or any(
                layer.bias is not None
                for layer in (self.mlp.gate_proj, self.mlp.up_proj)
            )
        ):
            raise ValueError(
                "Requires the frozen Qwen FP64 prefix and bias-free projections"
            )
        self.eps = norm.eps
        basis = torch.cat((a.r, d)) * (1 + norm.weight)
        self.gate = self.mlp.gate_proj(basis)
        self.up = self.mlp.up_proj(basis)
        self.empty = reader.logits(d.new_zeros((1, 8, 2)))
        self.cache_bytes = sum(
            x.numel() * x.element_size() for x in (self.gate, self.up, self.empty)
        )

    def logits(self, z):
        a = self.attention
        d = torch.expm1(4 * z.tanh()) * a.mass
        c = (d / (1 + d.sum(-1, keepdim=True))).flatten(1)
        residual = a.r + c @ a.dictionary
        s = torch.rsqrt(residual.square().mean(-1, keepdim=True) + self.eps)
        gate = torch.addmm(self.gate[0], c, self.gate[1:]) * s
        up = torch.addmm(self.up[0], c, self.up[1:]) * s
        delta = self.mlp.down_proj(self.mlp.act_fn(gate) * up)
        return a.norm(residual + delta) @ self.head.T

    @torch.no_grad()
    def score(self, z, kind):
        if (
            kind != "internal"
            or z.ndim != 3
            or z.shape[1:] != (8, 2)
            or z.dtype != torch.float64
        ):
            raise ValueError("Expected internal experience/relation writes")
        both, x, y = self.logits(
            torch.cat((z, z * z.new_tensor([1, 0]), z * z.new_tensor([0, 1])))
        ).chunk(3)
        raw = (both - x) - (y - self.empty)
        return (raw - raw.mean(-1, keepdim=True)) / self.scale
