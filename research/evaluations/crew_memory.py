"""Incremental gated processing of a small, fixed intervention alphabet.

The frozen MLP is exact for the given individual symbols. Only 64 gate
preactivations receive memory. The remaining channels can be cached.
"""

from dataclasses import dataclass

import crew_gemma
import rtm_qwen3_stream as qwen
import torch
from crew_world import SEEDS, TRAIN
from torch import nn
from torch.nn import functional as F

SYMBOLS = list("ABCDEFGHIJKLMN")
CHANNELS = 64
HIDDEN = 40
RANK = 16


def normalize(z):
    return F.rms_norm(z, (z.shape[-1],), eps=1e-6)


class Gate(nn.Module):
    def __init__(self, x, gate, up, down, gelu=False, post=None, eps=1e-6):
        super().__init__()
        self.gelu = gelu
        self.x = x
        self.post = post
        self.eps = eps
        # Select by frozen activation energy across the whole alphabet, before any task data.
        self.ix = ((gate * up).square().mean(0)).argsort(descending=True, stable=True)[
            :CHANNELS
        ]
        self.gate = gate[:, self.ix]
        self.scale = self.gate.square().mean(0).sqrt().clamp_min(1e-5)
        self.up = up[:, self.ix]
        self.down = down[:, self.ix].contiguous()
        self.base = F.linear(self.act(gate) * up, down)
        self.out = self.x + self.norm(self.base)
        self.raw = normalize(self.out)
        with torch.enable_grad():
            z = self.gate.detach().clone().requires_grad_()
            self.slope = torch.autograd.grad(self.act(z).sum(), z)[0].detach()

    def act(self, x):
        return F.gelu(x, approximate="tanh") if self.gelu else F.silu(x)

    def norm(self, x):
        if self.post is None:
            return x
        return F.rms_norm(x, (x.size(-1),), self.post, self.eps)

    def forward(self, token, write, mode):
        if mode == "off":
            return self.out[token]
        shift = write * self.scale
        if mode == "negative":
            shift = -shift
        if mode == "late":
            # Match the entire first-order effect, including derivative of the Gemma post-norm.
            d = F.linear(shift * self.slope[token] * self.up[token], self.down)
            if self.post is not None:
                v = self.base[token]
                s = v.square().mean(-1, keepdim=True) + self.eps
                d = (
                    (d - v * (d * v).mean(-1, keepdim=True) / s)
                    * torch.rsqrt(s)
                    * self.post
                )
            return self.out[token] + d
        g = self.gate[token]
        d = F.linear((self.act(g + shift) - self.act(g)) * self.up[token], self.down)
        return self.x[token] + self.norm(self.base[token] + d)


@torch.no_grad()
def bridge(tag):
    if tag == "gemma":
        x, ff = crew_gemma.load(SYMBOLS)
        z = F.rms_norm(x, (x.size(-1),), ff.pre, ff.eps)
        op = Gate(
            x, F.linear(z, ff.gate), F.linear(z, ff.up), ff.down, True, ff.post, ff.eps
        )
        ref = ff(x)
        digest = crew_gemma.DIGEST
    elif tag == "qwen":
        cfg, tok, tensors = qwen.load("06")
        codes = [tok.encode(s, add_special_tokens=False) for s in SYMBOLS]
        assert all(len(a) == 1 for a in codes)
        x = qwen.weight(
            tensors["token_embd.weight"], torch.tensor(codes).flatten().numpy()
        )[:, None, :]
        pos = torch.zeros((1, 1), dtype=torch.long)
        rotary = qwen.Qwen3RotaryEmbedding(cfg)
        for i in range(12):
            layer = qwen.block(cfg, tensors, i)
            x = (
                x
                + layer.self_attn(
                    layer.input_layernorm(x),
                    position_embeddings=rotary(x, pos),
                    attention_mask=None,
                )[0]
            )
            if i < 11:
                x = qwen.finish(x, layer)
        x = x[:, 0]
        z = layer.post_attention_layernorm(x)
        m = layer.mlp
        op = Gate(x, m.gate_proj(z), m.up_proj(z), m.down_proj.weight)
        ref = qwen.finish(x, layer)
        digest = qwen.DIGEST["06"]
    else:
        raise ValueError(tag)
    torch.testing.assert_close(op.out, ref, atol=2e-5, rtol=2e-5)
    assert torch.isfinite(ref).all()
    return op, digest


@dataclass
class State:
    h: torch.Tensor
    cells: torch.Tensor
    events: torch.Tensor

    def branch(self, count):
        return State(
            *(x.repeat_interleave(count, 0) for x in (self.h, self.cells, self.events))
        )


class Crew(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block
        width = block.out.size(-1)
        self.key = nn.Linear(width, 4)
        self.query = nn.Linear(HIDDEN + 4, 4)
        self.reader = nn.Linear(RANK, CHANNELS, bias=False)
        self.content = nn.Linear(width, 32)
        self.recur = nn.GRUCell(32 + 2 * RANK, HIDDEN)
        self.episode = nn.Linear(32, RANK)
        self.value = nn.Linear(HIDDEN, RANK)
        self.speed = nn.Linear(HIDDEN, 1)
        self.r = nn.Linear(HIDDEN, 3)
        self.y = nn.Linear(HIDDEN, 1)
        self.z = nn.Linear(HIDDEN, 1)

    def empty(self, n):
        return State(
            torch.zeros(n, HIDDEN), torch.zeros(n, 4, RANK), torch.zeros(n, 2, RANK)
        )

    def step(self, s, token, mode="inside", feedback=False):
        keys = self.key(self.block.raw)[token]
        q = self.query(torch.cat((s.h, keys), -1)).softmax(1)
        memory = (q[:, :, None] * s.cells).sum(1)
        write = 2 * torch.tanh(self.reader(memory))
        hidden = self.block(token, write, mode)
        u = torch.tanh(self.content(normalize(hidden)))
        h = self.recur(torch.cat((u, s.events.flatten(1)), -1), s.h)
        k = F.normalize(keys.softmax(1), dim=1)
        read = (k[:, :, None] * s.cells).sum(1)
        update = self.speed(h).sigmoid() * (self.value(h).tanh() - read)
        cells = s.cells + k[:, :, None] * update[:, None]
        if mode == "hold" and feedback:
            cells = s.cells
        # Latest raw event code for each of the two audit channels is separately available.
        slot = (token // 2).clamp(max=1)
        mask = F.one_hot(slot, 2).bool()[:, :, None] & (token < 4)[:, None, None]
        events = torch.where(mask, self.episode(u).tanh()[:, None], s.events)
        return State(h, cells, events)

    def history(self, past, mode):
        state = self.empty(len(past))
        for token in (2 * past[:, :, 0] + past[:, :, 1]).T:
            state = self.step(state, token, mode)
        return state

    def supervise(self, past, a, r, f, y, z, mode):
        s = self.history(past, mode)
        pred = self.r(s.h).gather(1, a[:, None])
        t = self.step(s, 4 + 2 * a + r, mode, True)
        u = self.step(t, 10 + 2 * y + f, mode, True)
        logits = torch.cat((pred, self.y(t.h), self.z(u.h)), 1)
        truth = torch.stack((r, y, z), dim=1).float()
        return F.binary_cross_entropy_with_logits(logits, truth)

    @torch.no_grad()
    def predict(self, past, mode):
        # Branch over possible replies only. Actual observations have no access to the other branches.
        n = len(past)
        s = self.history(torch.as_tensor(past), mode)
        pred = self.r(s.h).sigmoid()
        t = self.step(s.branch(6), 4 + torch.arange(6).repeat(n), mode, True)
        u = self.step(t.branch(4), 10 + torch.arange(4).repeat(n * 6), mode, True)
        return (
            pred.numpy(),
            self.y(t.h).sigmoid().reshape(n, 3, 2).numpy(),
            self.z(u.h).sigmoid().reshape(n, 3, 2, 2, 2).numpy(),
        )


def fit(block, split, data, mode):
    torch.manual_seed(SEEDS[split] + 5)
    model = Crew(block)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rows = tuple(torch.as_tensor(x) for x in data)
    assert len(data[0]) == TRAIN
    for i in range(0, TRAIN, 128):
        opt.zero_grad()
        loss = model.supervise(*(v[i : i + 128] for v in rows), mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model.eval()
