"""R1412–1443. Two independent memory biases at the last attention query."""

import rtm_trust_local_qwen as qwen
import rtm_trust_shift_precision as precision
import torch
from torch.nn import functional as F

PROMPT = "Given a past experience and a current relation, will this tool request succeed? Answer yes or no. Answer:"
POSITIONS = [3, 7]
PRIMARY = "attention"
INDICES = ((0, 2, 3, 7), (1, 4, 5, 6))


def write(x, w):
    # Each column is one attention head. The two memories share no coefficients.
    return torch.stack(
        [x[:, cols] @ block for cols, block in zip(INDICES, w.chunk(2), strict=True)],
        -1,
    )


def coefficients(z, mass):
    # Exact normalized change relative to the unperturbed attention average.
    d = torch.expm1(4 * z.tanh()) * mass
    return d / (1 + d.sum(-1, keepdim=True))


class Attention:
    def __init__(self, path):
        net = self.net = qwen.Frozen(path)
        self.last = precision.Final(net.layer)
        self.norm = precision.Norm(net.norm)
        self.head = net.head.double()
        self.shifted = net.shifted.double()
        layer = self.last.block
        self.attn = layer.self_attn
        ids = net.tokenizer(PROMPT, return_tensors="pt").input_ids[0]
        assert [net.tokenizer.decode(int(ids[k])) for k in POSITIONS] == [
            " experience",
            " relation",
        ]
        cache = {}

        def capture(_mod, args, kwargs, out):
            cache["x"] = kwargs["hidden_states"].detach()
            cache["weights"] = out[1][:, :, -1].detach()

        def residual(_mod, args):
            cache["r"] = args[0][:, -1].detach()

        with (
            self.attn.register_forward_hook(capture, with_kwargs=True),
            layer.post_attention_layernorm.register_forward_pre_hook(residual),
        ):
            self.ref = precision.forward(net, self.last, self.norm, PROMPT, 1)
        self.r = cache["r"]
        self.mass, self.dictionary = self.prepare(cache["x"], cache["weights"])
        self.zero = {}
        self.grad = {}
        self.scale = {}
        for permute in (False, True):
            shifts = torch.zeros(1, 8, 2, requires_grad=True, dtype=torch.float64)
            val = self.tail(shifts, permute)
            g = torch.autograd.grad(val.sum(), shifts)[0].detach()
            self.grad[permute] = g
            norm = (4 * g * self.mass).norm()
            assert norm.isfinite() and norm > 0
            self.scale[permute] = max(0.01, float(norm))

    @torch.no_grad()
    def prepare(self, x, weights):
        a = self.attn
        v = a.v_proj(x).view(1, x.size(1), -1, a.head_dim)
        v = v.repeat_interleave(a.num_key_value_groups, dim=2).transpose(1, 2)
        assert weights.shape == (1, 8, x.size(1))
        avg = (weights.unsqueeze(-1) * v).sum(2, keepdim=True)
        gate = a.q_proj(x[:, -1]).view(1, 8, 2, -1)[:, :, 1].sigmoid()
        delta = (v[:, :, POSITIONS] - avg) * gate[:, :, None]
        proj = a.o_proj.weight.view(-1, 8, a.head_dim)
        dictionary = torch.einsum("hkd,ohd->hko", delta[0], proj).reshape(16, -1)
        mass = weights[..., POSITIONS]
        assert (mass > 0).all() and (mass.sum(-1) < 1).all()
        return mass, dictionary

    def tail(self, coef, permute):
        net = self.last.block
        residual = self.r + coef.flatten(1) @ self.dictionary
        x = net.post_attention_layernorm(residual)
        if permute:
            gate = F.linear(x, self.shifted)
            out = net.mlp.down_proj(net.mlp.act_fn(gate) * net.mlp.up_proj(x))
        else:
            out = net.mlp(x)
        y = self.norm(residual + out) @ self.head.T
        return y[:, 1] - y[:, 0]

    def score(self, z, kind=PRIMARY):
        z = z.double()
        assert kind in (PRIMARY, "permuted", "tangent", "softmax")
        permute = kind == "permuted"
        scale = self.scale[permute]
        if kind == "tangent":
            return (4 * self.mass * z * self.grad[False]).sum((1, 2)) / scale
        coef = coefficients(z, self.mass)
        if kind == "softmax":
            return (coef * self.grad[False]).sum((1, 2)) / scale
        key = permute, len(z)
        if key not in self.zero:
            with torch.no_grad():
                self.zero[key] = self.tail(torch.zeros_like(coef), permute)
        return (self.tail(coef, permute) - self.zero[key]) / scale

    @torch.no_grad()
    def full(self, z):
        z = z.double()

        def inject(_m, args, kw):
            hidden = kw["hidden_states"]
            n, t = hidden.shape[:2]
            mask = kw["attention_mask"]
            if mask is None:
                mask = hidden.new_zeros(n, 8, t, t)
                mask.masked_fill_(
                    torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf")
                )
            else:
                mask = mask.expand(n, 8, t, t).clone()
            mask[:, :, -1, POSITIONS] += 4 * z.tanh()
            return args, {**kw, "attention_mask": mask}

        with self.attn.register_forward_pre_hook(inject, with_kwargs=True):
            y = precision.forward(self.net, self.last, self.norm, PROMPT, len(z))
        return y[:, 1] - y[:, 0]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    torch.set_num_threads(4)
    model = Attention(Path(sys.argv[1]))
    z = torch.randn((4, 8, 2), generator=torch.Generator().manual_seed(141201)) * 0.2
    fast = model.score(z)
    raw = (model.full(z) - model.full(torch.zeros_like(z))) / model.scale[False]
    print(model.scale, model.mass, fast, raw, (fast - raw).abs().max())
