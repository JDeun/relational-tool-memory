"""Use the experienced source in the value path, preserving the question gate."""

from contextlib import contextmanager

import torch
from rtm_repair_memodayspan_layer import SpanMemory, summarize


class GateMemory(SpanMemory):
    def pick(self, a, b, slots, tenant):
        if (
            not self.ready
            or a.shape != b.shape
            or a.ndim != 2
            or slots.shape != (len(a),)
            or tenant.shape != slots.shape
            or not torch.all((0 <= slots) & (slots < 64) & (0 <= tenant) & (tenant < 2))
        ):
            raise ValueError("Invalid source selection")
        return torch.where((self.relation[tenant, slots] > 0)[:, None], a, b)


def explicit(block, x, r, swap=False):
    gate, value = (r, x) if swap else (x, r)
    mlp = block.mlp
    n = block.post_attention_layernorm
    return x + mlp.down_proj(mlp.act_fn(mlp.gate_proj(n(gate))) * mlp.up_proj(n(value)))


def replay(block, x, r):
    n = block.post_attention_layernorm
    u = n(r)

    def substitute(module, args):
        return (u,)

    with block.mlp.up_proj.register_forward_pre_hook(substitute):
        return x + block.mlp(n(x))


@contextmanager
def intervene(block, mem, positions=None, slots=None, tenant=None):
    """Change only the value projection at the answer token, never the question gate."""
    source = []

    def before(module, args):
        if positions is None and slots is None and tenant is None:
            source.append(None)
            return
        if any(v is None for v in (positions, slots, tenant)):
            raise ValueError("Partial routing metadata")
        a, b, _ = summarize(args[0], positions)
        source.append(mem.pick(a, b, slots, tenant))

    def value(module, args):
        if source[0] is None:
            return
        # Compute normalization with exactly the same frozen parameters.
        # The original block normalization hook has already seen x.
        u = block.post_attention_layernorm.forward(source[0])
        result = args[0].clone()
        result[torch.arange(len(result)), positions[:, 2]] = u
        return (result,)

    with (
        block.post_attention_layernorm.register_forward_pre_hook(before),
        block.mlp.up_proj.register_forward_pre_hook(value),
    ):
        yield
    if len(source) != 1:
        raise ValueError("No unique post-attention state")
