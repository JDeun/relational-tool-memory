"""Four virtual K/V slots and content-free calibration, with a frozen Qwen3."""

import gc

import torch
from switch_keys import desired, fit_keys
from switch_qwen import PROMPTS, Reader, common_position, stream
from torch.nn import functional as F
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)

ALT = [
    f"Memory log. Consider {k} separate transmissions of a 512-byte block on the {color} channel. Does sending one 1024-byte preset dictionary save bytes overall? Answer A if yes and B if no."
    for color in ("red", "blue")
    for k in (8, 16, 32, 64)
]


class Centered:
    def __init__(self, original):
        self.raw = original
        self.prior = torch.zeros_like(original.prior)

    def logits(self, z, q):
        return self.raw.logits(z, q) - self.raw.prior[q]

    def hook(self, z, q):
        return self.raw.hook(z, q) - self.raw.prior[q]


@torch.no_grad()
def readers(tag):
    c, tok, tensors = stream.load(tag)
    pos = common_position(tok)
    parts, lengths = stream.prefix_batches(tok, tensors, [*PROMPTS, *ALT], 4)
    rotary = Qwen3RotaryEmbedding(c)
    for i in range(c.num_hidden_layers - 1):
        layer = stream.block(c, tensors, i)
        for j, (which, ends, x) in enumerate(parts):
            p = torch.arange(x.size(1))[None]
            parts[j] = (
                which,
                ends,
                layer(
                    x,
                    position_embeddings=rotary(x, p),
                    attention_mask=None,
                    position_ids=p,
                    use_cache=False,
                ),
            )
        del layer
    layer = stream.block(c, tensors, c.num_hidden_layers - 1)
    proj = stream.weight(tensors["output.weight"], [32, 33])
    norm = stream.weight(tensors["output_norm.weight"])
    del tensors, tok
    gc.collect()
    allres = torch.zeros((16, max(lengths), c.hidden_size))
    for which, _, x in parts:
        allres[which, : x.size(1)] = x
    views = []
    for offset in (0, 8):
        lens = torch.tensor(lengths[offset : offset + 8])
        x = allres[offset : offset + 8, : int(lens.max())]
        p = torch.arange(x.size(1))[None]
        # ALT shares its first words but may diverge before the original anchor.
        views.append(
            Reader(
                layer, x, lens - 1, rotary(x, p), pos if offset == 0 else 3, proj, norm
            )
        )
    shared, other = views
    slots = Slots(shared)
    unseen = Slots(other, slots)
    return (
        shared,
        slots,
        unseen,
        {
            "tag": tag,
            "sha256": stream.DIGEST[tag],
            "lengths": lengths,
            "shared": shared.info,
            "fitted": slots.info,
            "unseen": unseen.info,
        },
    )


class Slots(Reader):
    def __init__(self, old, transfer=None):
        self.layer, self.proj, self.norm = old.layer, old.proj, old.norm
        self.skip = old.skip
        a = self.layer.self_attn
        with torch.no_grad():
            n, s, _ = old.pre.shape
            b = torch.arange(n)
            q = a.q_norm(a.q_proj(old.pre).view(n, s, -1, a.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(old.pre).view(n, s, -1, a.head_dim)).transpose(1, 2)
            v = a.v_proj(old.pre).view(n, s, -1, a.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, *old.rot)
            self.q = q[b, :, old.ends, :]
            self.v = repeat_kv(v, a.num_key_value_groups)
            k = repeat_kv(k, a.num_key_value_groups)
            self.mask = torch.arange(s)[None] <= old.ends[:, None]
            scores = torch.einsum("bhd,bhsd->bhs", self.q, k) * a.scaling
            scores.masked_fill_(~self.mask[:, None], -torch.inf)
            if transfer is None:
                self.keys = torch.tensor(
                    fit_keys(
                        self.q.numpy(),
                        scores.logsumexp(-1).numpy(),
                        a.num_key_value_groups,
                        a.scaling,
                    ),
                    dtype=torch.float32,
                )
            else:
                self.keys = transfer.keys
            frozen = self.keys.repeat_interleave(a.num_key_value_groups, dim=0)
            self.k = torch.cat((frozen.unsqueeze(0).expand(n, -1, -1, -1), k), dim=2)
            prefix = torch.einsum("bhd,hkd->bhk", self.q, frozen) * a.scaling
            full = torch.cat((prefix, scores), -1).softmax(-1)
            self.alpha = full[:, :, :4]
            mix = torch.einsum("bhs,bhsd->bhd", full[:, :, 4:], self.v)
            self.base = self.skip + a.o_proj(mix.flatten(1))
            self.mask = F.pad(self.mask, (4, 0), value=True)
        if transfer is None:
            with torch.enable_grad():
                z = torch.zeros((8, a.v_proj.out_features * 4), requires_grad=True)
                g = torch.autograd.grad(
                    self.margin(self.base + self.linear(z, b)).sum(), z
                )[0]
            scale = 2 / max(g.norm(dim=1).median().item(), 1e-6)
            self.basis = (
                torch.linalg.qr(g.double().T, mode="reduced")[0].T.float() * scale
            )
        else:
            self.basis = transfer.basis
        self.effect = self.linear(
            self.basis.repeat(8, 1), b.repeat_interleave(8)
        ).reshape(8, 8, -1)
        self.prior = self.margin(self.base)
        self.info = {
            "prior": self.prior.tolist(),
            "alpha": self.alpha.mean(1).tolist(),
            "key_max_norm": self.keys.norm(dim=-1).max().item(),
            "basis_norm": self.basis[0].norm().item(),
            "max_abs_deviation": (self.alpha - 0.2 * torch.tensor(desired())[:, None])
            .abs()
            .max()
            .item(),
        }

    def expand(self, z):
        a = self.layer.self_attn
        v = z.reshape(len(z), 4, -1, a.head_dim).transpose(1, 2)
        return repeat_kv(v, a.num_key_value_groups)

    def linear(self, values, query):
        out = (self.expand(values) * self.alpha[query, :, :, None]).sum(2)
        return self.layer.self_attn.o_proj(out.flatten(1))

    @torch.no_grad()
    def hook(self, code, query):
        # Final query only. Earlier hidden states are causally upstream.
        a = self.layer.self_attn
        vals = torch.cat((self.expand(code @ self.basis), self.v[query]), dim=2)
        context = F.scaled_dot_product_attention(
            self.q[query, :, None],
            self.k[query],
            vals,
            attn_mask=self.mask[query, None, None],
            scale=a.scaling,
        )
        return self.margin(self.skip[query] + a.o_proj(context.flatten(1)))
