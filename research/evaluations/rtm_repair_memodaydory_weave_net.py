"""Two learned memory reads with optional ambient-state writes and an exact control."""

import math

import torch
import torch.nn.functional as F
from rtm_repair_memodaydory_weave_basis import encode, lift
from torch import nn


class Weave(nn.Module):
    def __init__(self):
        super().__init__()

        def linear(i, o=12):
            return nn.Linear(i, o, dtype=torch.float64)

        self.query1 = linear(12)
        self.query2 = linear(12)
        self.key1 = linear(15)
        self.key2 = linear(28)
        self.value1 = linear(15)
        self.common = linear(28)
        self.contrast = linear(28)
        self.head = linear(12, 1)

    def forward(self, episode, *, feedback=True, first=True, second=True, ambient=None):
        x = episode["x"]
        k = episode["keys"]
        other = episode["opposite"]
        bits = episode["bits"]
        a, b = episode["signs"].unbind(-1)
        center = k.mean(dim=1)
        key = k - center[:, None, :]
        one = torch.cat((key, bits), dim=-1)
        two = torch.cat(
            (key, other - center[:, None, :], bits, (a * b).unsqueeze(-1)), dim=-1
        )
        distance = math.log(2.0) * 0.5 * bits.sum(dim=-1)

        def attention(q, z):
            return F.softmax(
                distance + (q[:, None, :] * z).sum(dim=-1) / math.sqrt(12), dim=-1
            )

        def value(m, s):
            return (m * s).unsqueeze(-1)

        p = attention(self.query1(x - center), self.key1(one))
        d1 = (value(p, a) * torch.tanh(self.value1(one))).sum(dim=1) * int(first)
        if ambient is not None:
            state, basis = ambient
            h1 = lift(state, d1, basis)
            z1 = encode(h1, basis)
        else:
            z1 = x + d1
        query = z1 if feedback else x
        q = attention(self.query2(query - center), self.key2(two))
        common = value(q, (a + b) / 2) * torch.tanh(self.common(two))
        contrast = value(q, (a - b) / 2) * torch.tanh(self.contrast(two))
        d2 = (common + contrast).sum(dim=1) * int(second)
        if ambient is not None:
            h2 = lift(h1, d2, basis)
            z2 = encode(h2, basis)
        else:
            z2 = z1 + d2
        score = self.head(z2 - center).squeeze(-1)
        # Project the change in the query separately. Add the two write scores
        # after the read, without instantiating any ambient state vector.
        with torch.no_grad():
            direct_q = self.query2(x - center)
            if feedback:
                direct_q = direct_q + F.linear(d1, self.query2.weight)
            p2 = attention(direct_q, self.key2(two))
            direct_delta = (
                value(p2, (a + b) / 2) * torch.tanh(self.common(two))
                + value(p2, (a - b) / 2) * torch.tanh(self.contrast(two))
            ).sum(dim=1) * int(second)
            folded = (
                self.head(x - center).squeeze(-1)
                + (d1 + direct_delta) @ self.head.weight[0]
            )
        result = {
            "score": score,
            "folded": folded,
            "first": p,
            "second": q,
            "delta1": d1,
            "delta2": d2,
        }
        if ambient is not None:
            result.update(h1=h1, h2=h2)
        return result


def subset(episode, mask):
    return {k: v[mask] for k, v in episode.items()}


def no_states(episode):
    return {
        k: (torch.zeros_like(v) if k in ("x", "keys", "opposite") else v)
        for k, v in episode.items()
    }


def train(episode, y, t, seed, *, feedback=True):
    if (
        type(t) != int
        or t not in range(8)
        or y.shape != (8, 6, 2)
        or y.dtype != torch.bool
    ):
        raise ValueError("Invalid fold")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = Weave()
    use = torch.arange(8) != t
    data = subset(episode, use.repeat_interleave(24))
    labels = y[use][:, :, None, :].expand(-1, -1, 2, -1).reshape(-1).double()
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.01, foreach=False)
    for _ in range(64):
        opt.zero_grad(set_to_none=True)
        pred = net(data, feedback=feedback)["score"]
        loss = F.binary_cross_entropy_with_logits(pred, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(
            net.parameters(), max_norm=1.0, error_if_nonfinite=True
        )
        opt.step()
    return net.eval()
