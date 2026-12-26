"""R1447. Recompute Q, K and V after changing the query and two memory tokens."""

import sys
from pathlib import Path

import rtm_trust_shift_attention as base
import torch
from torch.nn import functional as F

PROMPT = base.PROMPT
SLOTS = [3, 7, -1]
BASIS = [3, 7, 10, 11, 12, 13, 16, 18]
QUERY = [1, 3, 6, 7]
precision = base.precision


def directions(h):
    a = h[BASIS] - h.mean(0)
    q, r = torch.linalg.qr(a.T, mode="reduced")
    basis = q.T * r.diag().sign()[:, None]
    assert ((basis * a).sum(1) > 0).all()
    torch.testing.assert_close(
        basis @ basis.T, torch.eye(8, dtype=h.dtype), atol=1e-12, rtol=0
    )
    return basis


def rotate(x, cos, sin):
    d = cos.size(-1)
    a, b = x[..., :d].chunk(2, dim=-1)
    return torch.cat((x[..., :d] * cos + torch.cat((-b, a), -1) * sin, x[..., d:]), -1)


def writes(x, w):
    return base.write(x, w).transpose(1, 2).double().tanh()


class Query:
    def __init__(self, path):
        self.backbone = base.Attention(path)
        self.net = self.backbone.net
        self.block = self.backbone.last.block
        self.attn = self.block.self_attn
        self.capture()

    @torch.no_grad()
    def capture(self):
        def save(_mod, args, kw):
            self.h = args[0][0].clone()
            self.cos, self.sin = [t.unsqueeze(2) for t in kw["position_embeddings"]]
            mask = kw.get("attention_mask")
            assert mask is None or mask[:, :, -1].abs().max() == 0

        with self.block.register_forward_pre_hook(save, with_kwargs=True):
            self.origin = precision.forward(
                self.net, self.backbone.last, self.backbone.norm, PROMPT, 1
            )
        self.ids = torch.tensor([3, 7, len(self.h) - 1])
        self.basis = directions(self.h)
        self.tokens = self.h[self.ids]
        self.lengths = self.tokens.norm(dim=1)
        self.k, self.v = self.kv(
            self.block.input_layernorm(self.h[None]), self.cos, self.sin
        )

    def kv(self, h, cos, sin):
        a = self.attn
        shape = (*h.shape[:2], -1, a.head_dim)
        k = rotate(a.k_norm(a.k_proj(h).view(shape)), cos, sin)
        return k, a.v_proj(h).view(shape)

    def offset(self, q, m):
        mem = (m @ self.basis) * self.lengths[None, :2, None] / (8**0.5)
        cur = (q.double() @ self.basis[:4]) * self.lengths[2] / 4
        return torch.cat((mem, cur[:, None]), dim=1)

    def read(self, q, m, swap=False):
        a = self.attn
        n = len(q)
        residual = self.tokens + self.offset(q, m)
        x = self.block.input_layernorm(residual)
        u, v = self.kv(x, self.cos[:, self.ids], self.sin[:, self.ids])
        k = self.k.expand(n, -1, -1, -1).index_copy(1, self.ids, u)
        value = self.v.expand(n, -1, -1, -1).index_copy(1, self.ids, v)
        query, gate = a.q_proj(x[:, -1]).view(n, 1, -1, 2 * a.head_dim).chunk(2, dim=-1)
        query = rotate(a.q_norm(query), self.cos[:, -1:], self.sin[:, -1:])
        # Keep heads grouped by KV head instead of materializing repeated keys and values.
        qg = query.reshape(n, k.size(2), a.num_key_value_groups, a.head_dim)
        weights = (qg @ k.permute(0, 2, 3, 1) * a.scaling).softmax(-1)
        attended = weights @ value.transpose(1, 2)
        gated = attended.reshape(n, -1) * gate.reshape(n, -1).sigmoid()
        r = residual[:, -1] + a.o_proj(gated)
        h = self.block.post_attention_layernorm(r)
        mlp = self.block.mlp
        if swap:
            g = F.linear(h, self.backbone.shifted)
            y = mlp.down_proj(mlp.act_fn(g) * mlp.up_proj(h))
        else:
            y = mlp(h)
        logits = self.backbone.norm(r + y) @ self.backbone.head.T
        return logits[:, 1] - logits[:, 0]

    def reference(self, q, swap=False):
        zero = torch.zeros((len(q), 2, 8), dtype=torch.float64, requires_grad=True)
        f = self.read(q, zero, swap)
        g = torch.autograd.grad(f.sum(), zero)[0]
        assert torch.isfinite(g).all()
        return f.detach(), g, g.flatten(1).norm(dim=1).clamp_min(0.01)

    @torch.no_grad()
    def full(self, q, m):
        def inject(_mod, args):
            y = args[0].clone()
            y[:, self.ids] += self.offset(q, m)
            return (y, *args[1:])

        with self.block.register_forward_pre_hook(inject):
            a = precision.forward(
                self.net, self.backbone.last, self.backbone.norm, PROMPT, len(q)
            )
        return a[:, 1] - a[:, 0]


def probe(net):
    rng = torch.Generator().manual_seed(144701)
    q = torch.rand((4, 4), generator=rng, dtype=torch.float64) * 2 - 1
    m = torch.randn((4, 2, 8), generator=rng, dtype=torch.float64).tanh()
    full = net.full(q, m)
    ref, g, scale = net.reference(q)
    replay = net.read(q, m)
    error = (replay - full).abs().max().item()
    zero = (net.full(q, torch.zeros_like(m)) - ref).abs().max().item()
    eps = 1e-5
    diff = (net.read(q, eps * m) - net.read(q, -eps * m)) / (2 * eps)
    gradient = (diff - (g * m).sum((1, 2))).abs().max().item()
    assert max(error, zero) <= 1e-9 and gradient <= 1e-6
    return {"error": error, "zero": zero, "gradient": gradient, "scale": scale.tolist()}


if __name__ == "__main__":
    torch.set_num_threads(4)
    print(probe(Query(Path(sys.argv[1]))))
