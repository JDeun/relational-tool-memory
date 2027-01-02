"""One shared pre-question value vector in the final Qwen3 attention block."""

import gc

import numpy as np
import rtm_qwen3_stream as stream
import torch
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)

PROMPTS = [
    f"Memory log. For stream {slot}, is it worth sending a 1024-byte compression dictionary once for {k} independent copies of a 512-byte payload? A for yes, B for no. Reply A or B."
    for slot in ("red", "blue")
    for k in (8, 16, 32, 64)
]


def common_position(tok):
    seq = [tok.encode(stream.prompt(s), add_special_tokens=False) for s in PROMPTS]
    # The anchor is before the color or count. Causality guarantees common Qwen context.
    first = next(i for i, col in enumerate(zip(*seq)) if len(set(col)) > 1)
    if first < 4:
        raise ValueError("missing common prefix")
    return first - 1


@torch.no_grad()
def make(tag):
    c, tok, tensors = stream.load(tag)
    parts, lengths = stream.prefix_batches(tok, tensors, PROMPTS, 8)
    pos = common_position(tok)
    ((which, ends, x),) = parts
    order = torch.as_tensor(np.argsort(which))
    x = x[order]
    ends = ends[order]
    rotary = Qwen3RotaryEmbedding(c)
    positions = torch.arange(x.size(1))[None]
    rot = rotary(x, positions)
    for i in range(c.num_hidden_layers - 1):
        layer = stream.block(c, tensors, i)
        x = layer(
            x,
            position_embeddings=rot,
            attention_mask=None,
            position_ids=positions,
            use_cache=False,
        )
        del layer
    layer = stream.block(c, tensors, c.num_hidden_layers - 1)
    proj = stream.weight(tensors["output.weight"], np.arange(32, 34))
    norm = stream.weight(tensors["output_norm.weight"])
    del tensors, tok, parts
    gc.collect()
    model = Reader(layer, x, ends, rot, pos, proj, norm)
    model.info.update(tag=tag, sha256=stream.DIGEST[tag], lengths=lengths, location=pos)
    return model


class Reader:
    def __init__(self, layer, x, ends, rot, anchor, proj, norm):
        self.layer, self.proj, self.norm = layer, proj, norm
        self.ends, self.rot, self.anchor = ends, rot, anchor
        with torch.no_grad():
            a = layer.self_attn
            self.pre = layer.input_layernorm(x)
            n, s, _ = x.shape
            assert n == 8 and proj.shape[0] == 2
            b = torch.arange(n)
            self.skip = x[b, ends]
            self.base = (
                self.skip
                + a(self.pre, position_embeddings=rot, attention_mask=None)[0][b, ends]
            )
            q = a.q_norm(a.q_proj(self.pre).view(n, s, -1, a.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(self.pre).view(n, s, -1, a.head_dim)).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *rot)
            k = repeat_kv(k, a.num_key_value_groups)
            final = q[b, :, ends, :]
            scores = torch.einsum("bhd,bhsd->bhs", final, k) * a.scaling
            scores.masked_fill_(
                torch.arange(s)[None, None, :] > ends[:, None, None], -torch.inf
            )
            self.alpha = scores.softmax(-1)[:, :, anchor]
            delta = (self.pre[:, anchor] - self.pre[:1, anchor]).abs().max().item()
            assert delta < 2e-4
        # Use natural, unedited output derivatives. Neither test labels nor
        # intervention outcomes enter this local coordinate system.
        with torch.enable_grad():
            values = torch.zeros((n, a.v_proj.out_features), requires_grad=True)
            grad = torch.autograd.grad(
                self.margin(self.base + self.linear(values, b)).sum(), values
            )[0]
        q, r = torch.linalg.qr(grad.double().T, mode="reduced")
        scale = 2.0 / max(grad.norm(dim=1).median().item(), 1e-6)
        self.basis = q.T.float() * scale
        self.effect = self.linear(
            self.basis.repeat(n, 1), b.repeat_interleave(n)
        ).reshape(n, n, -1)
        self.prior = self.margin(self.base)
        self.info = {
            "scale": scale,
            "alpha": self.alpha.tolist(),
            "qr": r.diag().tolist(),
            "common_prefix_delta": delta,
            "prior": self.prior.tolist(),
        }

    def linear(self, values, query):
        a = self.layer.self_attn
        per_head = values.reshape(len(values), -1, a.head_dim).repeat_interleave(
            a.num_key_value_groups, dim=1
        )
        return a.o_proj((per_head * self.alpha[query, :, None]).flatten(1))

    def margin(self, res):
        logits = stream.output(stream.finish(res, self.layer), self.proj, self.norm)
        return logits[:, 0] - logits[:, 1]

    def logits(self, code, query):
        # Affine in the edited V until the original final MLP and RMSNorm.
        return self.margin(
            self.base[query]
            + torch.bmm(code[:, None, :], self.effect[query]).squeeze(1)
        )

    @torch.no_grad()
    def hook(self, code, query):
        # Independent replay using v_proj in unmodified Transformers attention.
        a = self.layer.self_attn

        def write(_mod, _args, out):
            adjusted = out.clone()
            adjusted[:, self.anchor] += code @ self.basis
            return adjusted

        handle = a.v_proj.register_forward_hook(write)
        try:
            out = a(self.pre[query], position_embeddings=self.rot, attention_mask=None)[
                0
            ]
        finally:
            handle.remove()
        return self.margin(
            self.skip[query] + out[torch.arange(len(code)), self.ends[query]]
        )
