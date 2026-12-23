"""Layer-17 states and fresh scores for repeated changes of source trust."""

import torch
from rtm_repair_memodayconfidencecost_layer import _head
from rtm_repair_memodaygroupcost_layer import _pack


class Reader:
    """Share only report inputs, topology, frozen block and folded coefficients.

    Call under inference_mode. Validate the range of p before the timed loop.
    Each cache is owned by the caller and is independent of the current trust.
    """

    def __init__(self, block, raw, heads, index, gemma):
        self.mlp = block.mlp
        self.norm = (
            block.pre_feedforward_layernorm if gemma else block.post_attention_layernorm
        )
        self.post = block.post_feedforward_layernorm if gemma else torch.nn.Identity()
        device = next(self.mlp.parameters()).device
        inputs = torch.as_tensor(raw["x"], device=device)
        self.x, self.endpoints = _pack(inputs, torch.as_tensor(index))
        self.width = self.x.shape[1]
        self.coeff = {
            key: _head(heads, key, self.width, device)[:2]
            for key in ("inside", "avgX", "avgZ")
        }

    def _pairs(self, values):
        return values.index_select(0, self.endpoints.flatten()).view(2, 16, 16, -1)

    def _blend(self, values, p):
        # Two institutions share the same 256 pairs, with independent weights.
        left, right = self._pairs(values)
        return torch.lerp(right, left, p).view(512, -1)

    def _factors(self):
        h = self.norm(self.x)
        return self.mlp.act_fn(self.mlp.gate_proj(h)), self.mlp.up_proj(h)

    def prepare(self, arm):
        if arm in (0, 2):
            return ()
        if arm == 1:
            gate, up = self._factors()
            down = self.mlp.down_proj(gate * up)
            gl, gr = self._pairs(gate)
            ul, ur = self._pairs(up)
            product = ((gl - gr) * (ul - ur)).view(256, -1)
            # The two endpoints already account for any affine bias.
            correction = torch.nn.functional.linear(product, self.mlp.down_proj.weight)
            return down, correction
        if arm in (3, 4):
            x = self.x
        elif arm == 5:
            x = self._pairs(self.x).mean(0).view(256, self.width)
        else:
            raise ValueError("Unknown reader arm")
        return (x + self.post(self.mlp(self.norm(x))),)

    def read(self, arm, cache, p):
        if p.shape != (32,) or p.dtype != torch.float32 or p.device != self.x.device:
            raise ValueError("Expected 32 FP32 left weights on the input device")
        p = p.view(2, 16, 1, 1)
        if arm == 0:
            gate, up = self._factors()
            value = self._blend(gate, p).mul_(self._blend(up, p))
            state = self._blend(self.x, p).add_(self.post(self.mlp.down_proj(value)))
        elif arm == 1:
            down, correction = cache
            delta = self._blend(down, p)
            delta.view(2, 16, 16, self.width).addcmul_(
                correction.view(16, 16, self.width), p * (1 - p), value=-1
            )
            # Gemma normalizes the reconstructed projection before the residual.
            state = self._blend(self.x, p).add_(self.post(delta))
        elif arm == 2:
            state = self._blend(self.x, p)
        elif arm in (3, 4):
            (z,) = cache
            state = self._blend(z, p)
        elif arm == 5:
            (off,) = cache
            state = off.repeat(2, 1)
        else:
            raise ValueError("Unknown reader arm")
        key = "avgX" if arm == 2 else "avgZ" if arm == 3 else "inside"
        w, b = self.coeff[key]
        scores = (state.view(-1, 2, 4, self.width) * w).sum(-1) + b
        return state, scores.view(32, 16)
