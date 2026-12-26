"""R1784. Shared writes to seven experience positions and one relation position."""

import math
from unittest.mock import patch

import rtm_trust_cause_slots as data
import torch

fit = data.fit
net = fit.net
base = net.base
attention = base.attention
PROMPT = (
    "Given the latest experience, the preceding experience, the third experience, "
    "the fourth experience, the fifth experience, the sixth experience, the seventh "
    "experience and a current relation, classify the tool state as stable, changed, "
    "faulty or restored. State:"
)
POSITIONS = list(range(3, 32, 4))
ARMS = fit.ARMS + ("latest", "reverse")


def corners(z):
    past = z.clone()
    past[..., -1] = 0
    recent = z.clone()
    recent[..., :-1] = 0
    return torch.cat([z, past, recent, torch.zeros_like(z)])


def writes(x, w, kind):
    past = x[:, 8:64].reshape(-1, 7, 8)
    if kind == "reverse":
        n = x[:, 72, None].long()
        j = torch.arange(7, device=x.device)[None, :]
        order = torch.where(j < n, n - 1 - j, j)
        past = past.gather(1, order[..., None].expand_as(past))
    episodes = (past @ w[0]).transpose(1, 2)
    current = x[:, 64:72] @ w[1]
    if kind == "latest":
        episodes = episodes.clone()
        episodes[..., 1:] = 0
    elif kind == "no_episode":
        episodes = torch.zeros_like(episodes)
    elif kind == "no_relation":
        current = torch.zeros_like(current)
    return torch.cat([episodes, current.unsqueeze(-1)], -1)


def mixed_hessian(fn):
    z = torch.zeros((1, 8, 8), dtype=torch.float64, requires_grad=True)
    responses = base.center(fn(z))[0]
    parts = []
    for a in responses:
        g = torch.autograd.grad(a, z, create_graph=True, retain_graph=True)[0][0, :, -1]
        parts.append(
            torch.stack(
                [
                    torch.autograd.grad(t, z, retain_graph=True)[0][0, :, :7].reshape(
                        -1
                    )
                    for t in g
                ]
            )
        )
    h = torch.stack(parts).detach()
    assert h.shape == (4, 8, 56) and h.isfinite().all()
    scale = float(h.square().sum((1, 2)).mean().sqrt())
    assert scale > 1e-6
    return h, scale


def contract(z, h):
    return torch.einsum("bi,kij,bj->bk", z[..., -1], h, z[..., :-1].flatten(1))


class Reader(base.Reader):
    def __init__(self, path):
        super().__init__(path)
        self.capture()
        self.h = {}
        for swap in (False, True):
            self.h[swap], self.scale[swap] = mixed_hessian(
                lambda z, swap=swap: self.logits(z, swap)
            )

    @torch.no_grad()
    def capture(self):
        a = self.base
        layer = a.last.block
        ids = a.net.tokenizer(PROMPT, return_tensors="pt").input_ids[0]
        assert [a.net.tokenizer.decode(int(ids[k])) for k in POSITIONS] == [
            " experience"
        ] * 7 + [" relation"]
        cache = {}

        def capture(_module, _args, kwargs, out):
            cache["x"] = kwargs["hidden_states"].detach()
            cache["weights"] = out[1][:, :, -1].detach()

        def residual(_module, args):
            cache["r"] = args[0][:, -1].detach()

        with (
            a.attn.register_forward_hook(capture, with_kwargs=True),
            layer.post_attention_layernorm.register_forward_pre_hook(residual),
        ):
            attention.precision.forward(a.net, a.last, a.norm, PROMPT, 1)
        a.r = cache["r"]
        x, weights = cache["x"], cache["weights"]
        attn = a.attn
        values = attn.v_proj(x).view(1, x.size(1), -1, attn.head_dim)
        values = values.repeat_interleave(attn.num_key_value_groups, dim=2).transpose(
            1, 2
        )
        assert weights.shape == (1, 8, x.size(1))
        avg = (weights.unsqueeze(-1) * values).sum(2, keepdim=True)
        gate = attn.q_proj(x[:, -1]).view(1, 8, 2, -1)[:, :, 1].sigmoid()
        delta = (values[:, :, POSITIONS] - avg) * gate[:, :, None]
        proj = attn.o_proj.weight.view(-1, 8, attn.head_dim)
        a.dictionary = torch.einsum("hkd,ohd->hko", delta[0], proj).reshape(64, -1)
        a.mass = weights[..., POSITIONS]
        assert (a.mass > 0).all() and (a.mass.sum(-1) < 1).all()

    def logits(self, z, swap=False):
        return self.tail(attention.coefficients(z, self.base.mass), swap)

    def score(self, z, k):
        if k == "direct":
            signal = z[..., :7].sum(-1) * z[..., -1] / math.sqrt(7)
            return base.center(signal[:, ::2] - signal[:, 1::2])
        if k in ("mixed", "same_mixed"):
            return contract(z, self.h[False]) / self.scale[False]
        assert k in ARMS
        swap = k == "permuted"
        s = net.joint(self.logits(corners(z), swap)) / self.scale[swap]
        return s.roll(1, -1) if k == "rotate" else s

    def full(self, z):
        with (
            patch.object(base, "PROMPT", PROMPT),
            patch.object(attention, "POSITIONS", POSITIONS),
        ):
            return super().full(z)


def forecast(model, x, w, k):
    return fit.revise(x, model.score(writes(x, w, k), k))


def probe(model):
    with torch.no_grad():
        rng = torch.Generator().manual_seed(178301)
        z = torch.randn((6, 8, 8), generator=rng, dtype=torch.float64) * 0.2
        inputs = corners(z)
        err = (model.logits(inputs) - model.full(inputs)).abs().max().item()
        assert err <= 1e-8
        derivatives = []
        for swap in (False, True):
            h = z * 0.001
            v = h.clone()
            v[..., -1] *= -1
            logits = model.logits(torch.cat([h, -h, v, -v]), swap).chunk(4)
            finite = base.center((logits[0] - logits[2]) + (logits[1] - logits[3])) / (
                4e-6
            )
            derivatives.append((contract(z, model.h[swap]) - finite).abs().max().item())
        assert max(derivatives) < 1e-6, derivatives
        return [err, *derivatives]
