"""Four feature contrasts independently edit the final decoder MLP input."""

import torch
from rtm_repair_memolearn_layer import rms
from rtm_repair_memopos_run import read_distances
from torch import nn
from torch.nn import functional as F

SEED = 750301
MODES = ("internal", "single", "external", "direct")


def measure(a, b, q):
    return torch.stack(read_distances(a, b, q), dim=1)


class Write(nn.Module):
    def __init__(self, width, features, split):
        super().__init__()
        if not 0 < split < features:
            raise ValueError("Invalid channel boundary")
        self.split = split
        self.condition = nn.Linear(width, 8, bias=False)
        self.metric = nn.Linear(8, features, bias=False)
        self.direction = nn.Parameter(torch.empty(4, width))
        nn.init.zeros_(self.metric.weight)
        nn.init.normal_(self.direction, std=0.02)

    def forward(self, h, dist, single=False):
        if h.ndim != 2 or dist.shape != (len(h), 2, self.metric.out_features):
            raise ValueError("Expected separate episode and relation distances")
        diagonal = 1 + 0.25 * torch.tanh(
            self.metric(torch.tanh(self.condition(h / rms(h))))
        )
        weighted = diagonal[:, None, :] * dist
        z = torch.cat(
            (
                weighted[:, :, : self.split].sum(-1),
                weighted[:, :, self.split :].sum(-1),
            ),
            1,
        )
        if single:
            # Supply the same scalar to every row, retaining all trainable parameters.
            u = 0.25 * (z[:, 0] + z[:, 2]) + 0.75 * (z[:, 1] + z[:, 3])
            z = u[:, None].expand_as(z)
        edit = torch.tanh(32 * z) @ self.direction / 2
        return edit, z


def response(tail, rec, net, dist, mode):
    h = rec["h"]
    if mode not in MODES:
        raise ValueError("Unknown intervention")
    step, z = net(h, dist, mode == "single")
    if mode == "direct":
        score = 32 * (step * (1 + torch.tanh(h / rms(h)))).mean(1)
        logits = torch.stack([score, -score], 1)
    elif mode == "external":
        end = rec["replayed"]
        logits = tail.project(end + rms(end) * step)
    else:
        logits = tail.project(tail.replay(h + rms(h) * step, rec["skip"], rec["aux"]))
    return logits, z


def fit(tail, rec, dist, target, mode, split):
    if len(dist) != 768 or target.shape != (768,) or len(rec["h"]) != 768:
        raise ValueError("Use only R7435 in three rotations")
    torch.manual_seed(SEED)
    with torch.enable_grad():
        net = Write(rec["h"].shape[-1], dist.shape[-1], split).to(dist.device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        losses = []
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            logits, _ = response(tail, rec, net, dist, mode)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        curve = torch.stack(losses)
    if not torch.isfinite(curve).all():
        raise ValueError("Nonfinite objective")
    return net.eval().requires_grad_(False), curve
