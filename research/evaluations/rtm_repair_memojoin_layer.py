"""Two independently encoded records. Only the frozen decoder sees their joint write."""

import torch
from rtm_repair_memolearn_layer import rms
from torch import nn
from torch.nn import functional as F

MODES = ("internal", "external", "bilinear")
SEED = 762301
STEPS = 80


class Join(nn.Module):
    def __init__(self, width, features, split):
        super().__init__()
        if not 0 < split < features:
            raise ValueError("Missing channel boundary")
        self.split = split
        self.context = nn.Linear(width, 8, bias=False)
        self.metric = nn.Linear(8, features, bias=False)
        self.direction = nn.Parameter(torch.empty(4, width))
        nn.init.zeros_(self.metric.weight)
        nn.init.normal_(self.direction, std=0.02)

    def forward(self, h, x, orientation):
        if x.shape != (len(h), 2, self.metric.out_features) or orientation.shape != (
            len(h),
        ):
            raise ValueError("Two records and one answer ordering required")
        weight = 1.0 + 0.5 * torch.tanh(
            self.metric(torch.tanh(self.context(h / rms(h))))
        )

        def pool(v):
            return torch.stack(
                [v[..., : self.split].sum(-1), v[..., self.split :].sum(-1)], -1
            )

        # Only query context and shared parameters can modify each record.
        local = pool(x)
        shared = pool(x * weight[:, None])
        evidence = torch.cat([local, shared], -1)
        t = torch.tanh(16 * evidence) * 0.5
        episode = t[..., :2] @ self.direction[:2]
        relation = t[..., 2:] @ self.direction[2:]

        def ordered(pair):
            return torch.stack([pair[:, 0], pair[:, 1] * orientation[:, None]], 1)

        return ordered(episode), ordered(relation), evidence


def render(tail, rec, mode, one, two):
    if mode == "bilinear":
        score = 32 * (one * two).mean(1)
        return torch.stack([score, -score], 1)
    if mode == "external":
        h = rec["replayed"]
        return tail.project(h + rms(h) * F.silu(one + two))
    if mode != "internal":
        raise ValueError("Unknown readout")
    h = rec["h"]
    return tail.project(tail.replay(h + rms(h) * (one + two), rec["skip"], rec["aux"]))


def fit(tail, rec, x, orientation, label, mode, split):
    n = len(x)
    if n != 512 or label.shape != (n,) or len(rec["h"]) != n or mode not in MODES:
        raise ValueError("Development set required")
    torch.manual_seed(SEED)
    with torch.enable_grad():
        net = Join(rec["h"].shape[1], x.shape[-1], split).to(x.device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        base = tail.project(rec["replayed"]).detach()
        trace = []
        for _ in range(STEPS):
            opt.zero_grad(set_to_none=True)
            a, b, _ = net(rec["h"], x, orientation)
            y = render(tail, rec, mode, *(a + b).unbind(1))
            loss = F.cross_entropy(y if mode == "bilinear" else y - base, label)
            loss.backward()
            opt.step()
            trace.append(loss.detach())
    curve = torch.stack(trace)
    if not torch.isfinite(curve).all():
        raise ValueError("Invalid training curve")
    return net.eval().requires_grad_(False), curve


def paths(tail, rec, nets, x, orientation):
    def read(net):
        return net(rec["h"], x, orientation)

    a, b, signals = read(nets[0])
    left, right = (a + b).unbind(1)
    zero = torch.zeros_like(left)

    def internal(pair):
        return render(tail, rec, "internal", *pair)

    logits = [internal((left, right)), internal((left, zero)), internal((zero, right))]
    for m, mode in zip(nets[1:], MODES[1:], strict=True):
        u, v, _ = read(m)
        logits.append(render(tail, rec, mode, *(u + v).unbind(1)))
    logits.extend([internal(a.unbind(1)), internal(b.unbind(1))])
    return torch.stack(logits), torch.stack([left + right, left, right]), signals
