"""Independent numeric, symbolic and position writes from a single tool memory."""

import rtm_repair_memojoin_layer as old
import torch
from rtm_repair_memolearn_layer import rms
from torch import nn
from torch.nn import functional as F

MODES = (*old.MODES, "masked")


class Joint(nn.Module):
    def __init__(self, width, features, split, masked=False):
        super().__init__()
        base, position = split
        if not 0 < base < position < features:
            raise ValueError("Three independent channels required")
        self.split = split
        self.masked = masked
        self.context = nn.Linear(width, 8, bias=False)
        self.metric = nn.Linear(8, features, bias=False)
        self.direction = nn.Parameter(torch.empty(6, width))
        nn.init.zeros_(self.metric.weight)
        nn.init.normal_(self.direction, std=0.02)

    def forward(self, h, x, orientation):
        if x.shape != (len(h), 2, self.metric.out_features) or orientation.shape != (
            len(h),
        ):
            raise ValueError("Unpaired memory writes")
        b, p = self.split
        if self.masked:
            x = torch.cat([x[..., :p], torch.zeros_like(x[..., p:])], -1)
        weight = 1 + 0.5 * torch.tanh(self.metric(torch.tanh(self.context(h / rms(h)))))

        def pool(v):
            return torch.stack(
                [v[..., :b].sum(-1), v[..., b:p].sum(-1), v[..., p:].sum(-1)], -1
            )

        evidence = torch.cat([pool(x), pool(x * weight[:, None])], -1)
        t = 0.5 * torch.tanh(16 * evidence)

        def ordered(v):
            return torch.stack([v[:, 0], v[:, 1] * orientation[:, None]], 1)

        return (
            ordered(t[..., :3] @ self.direction[:3]),
            ordered(t[..., 3:] @ self.direction[3:]),
            evidence,
        )


def side_logits(evidence):
    # Shared metric, before the answer orientation is applied to the right edit.
    return 16 * evidence[..., 3:].sum(-1)


def losses(tail, rec, net, x, orientation, label, first, mode):
    a, b, z = net(rec["h"], x, orientation)
    destination = "internal" if mode == "masked" else mode
    y = old.render(tail, rec, destination, *(a + b).unbind(1))
    if destination != "bilinear":
        y = y - tail.project(rec["replayed"])
    pair = F.cross_entropy(y, label)
    side = F.binary_cross_entropy_with_logits(side_logits(z), first)
    return torch.stack([pair + side, pair, side])


def fit(tail, rec, x, orientation, label, first, mode, split):
    if (
        len(x) != 1024
        or label.shape != (1024,)
        or first.shape != (1024, 2)
        or len(rec["h"]) != len(x)
        or mode not in MODES
    ):
        raise ValueError("Unmatched development budget")
    torch.manual_seed(old.SEED)
    with torch.enable_grad():
        net = Joint(rec["h"].shape[1], x.shape[-1], split, mode == "masked").to(
            x.device
        )
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        trace = []
        for _ in range(old.STEPS):
            opt.zero_grad(set_to_none=True)
            loss = losses(tail, rec, net, x, orientation, label, first, mode)
            loss[0].backward()
            opt.step()
            trace.append(loss.detach())
        curve = torch.stack(trace)
    if not torch.isfinite(curve).all():
        raise ValueError("Nonfinite loss")
    return net.eval().requires_grad_(False), curve


def paths(tail, rec, nets, x, orientation):
    if len(nets) != 4:
        raise ValueError("Expected four development fits")
    logits, steps, z = old.paths(tail, rec, nets[:3], x, orientation)
    a, b, baseline = nets[-1](rec["h"], x, orientation)
    masked = old.render(tail, rec, "internal", *(a + b).unbind(1))
    side = torch.stack([side_logits(z), side_logits(baseline)])
    return torch.cat([logits, masked[None]]), steps, z, side
