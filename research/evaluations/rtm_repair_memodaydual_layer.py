"""Two day-specific writes with opposite signs on the same role contrast."""

import rtm_repair_memodaycontext_layer as scalar
import torch
from rtm_repair_memomatrix_layer import pick, rms
from torch import nn
from torch.nn import functional as F

PATHS = ("internal", "external", "direct")


class Dual(nn.Module):
    """Use eight groups of channels. No scalar trust decision before writing."""

    def __init__(self, width):
        super().__init__()
        if width < 8 or width % 8:
            raise ValueError("Need eight equal channel groups")
        self.project = nn.Linear(width, 8, bias=False)
        self.E = nn.Parameter(torch.empty(8, width))
        self.D = nn.Parameter(torch.empty(8, width))
        nn.init.normal_(self.E, std=0.01)
        nn.init.normal_(self.D, std=0.01)

    def direction(self, x):
        return self.project(x).tanh()

    def writes(self, direction, pairs):
        if pairs.shape != (len(direction), 2) or direction.shape != (len(pairs), 8):
            raise ValueError("Need a direction and two candidates for each row")
        a, b = pairs.unbind(1)
        t = direction.repeat_interleave(self.E.shape[1] // 8, dim=1)
        return (self.E[a] + self.D[a] * t) * 0.5, (self.E[b] - self.D[b] * t) * 0.5


def response(tail, sub, write, path):
    if path == "internal":
        delta = rms(sub["h"]) * write
        final = tail.replay(sub["h"] + delta, sub["skip"], sub["aux"])
        return tail.project(final), delta
    if path == "external":
        final = tail.replay(sub["h"], sub["skip"], sub["aux"])
        delta = rms(final) * write
        return tail.external(final, delta), delta
    if path == "direct":
        delta = rms(sub["final"]) * write
        return tail.project(delta), delta
    raise ValueError("Unknown path")


def fit(seed, path, tail, train, x, pair, y):
    if (
        path not in PATHS
        or x.shape != (128, tail.width)
        or pair.shape != (32, 2)
        or y.shape != (128, 32)
    ):
        raise ValueError("Expected training views")
    if not ((y[..., None] == pair).sum(-1) == 1).all():
        raise ValueError("Invalid training day")
    torch.manual_seed(seed)
    net = Dual(tail.width).to(x.device)
    opt = torch.optim.AdamW(
        [
            {"params": net.project.parameters(), "lr": 0.0015},
            {"params": [net.E, net.D], "lr": 0.004},
        ],
        weight_decay=0.01,
        foreach=False,
    )
    losses = []
    with torch.enable_grad():
        for step, ix in enumerate(scalar.schedule(seed, x.device)):
            if step in (256, 352):
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            p, o = ix // 32, ix % 32
            u, v = net.writes(net.direction(x[p]), pair[o])
            logits, _ = response(tail, pick(train, p), u + v, path)
            loss = F.cross_entropy(logits, y[p, o])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)


@torch.no_grad()
def predict(net, tail, rec, direction, test, path, correction=None):
    """Evaluate each branch independently. Keep complete logits for every edit."""
    if correction is not None and path != "internal":
        raise ValueError("Audit restoration on the internal path only")
    traces = []
    for rows in torch.arange(len(direction) * len(test), device=direction.device).split(
        512
    ):
        p, o = rows // len(test), rows % len(test)
        sub = pick(rec, p)
        t = direction[p]
        u, v = net.writes(t, test[o])
        logits, delta = response(tail, sub, u + v, path)
        d = {"main": logits}
        if correction is not None:
            d["noEpisode"], _ = response(tail, sub, v, path)
            d["noRelation"], _ = response(tail, sub, u, path)
            for name, table in zip(("wrong", "restored"), correction, strict=True):
                a, b = net.writes(t, table[o])
                values, edit = response(tail, sub, a + b, path)
                if not torch.equal(a, u):
                    raise AssertionError(
                        "Supplier change leaked into the individual slot"
                    )
                if name == "restored" and not (
                    torch.equal(b, v)
                    and torch.equal(edit, delta)
                    and torch.equal(values, logits)
                ):
                    raise AssertionError("Failed exact restoration")
                d[name] = values
                d[name + "Norm"] = (edit - delta).norm(dim=1, keepdim=True)
        traces.append(d)
    return {
        k: torch.cat([d[k] for d in traces]).reshape(len(direction), len(test), -1)
        for k in traces[0]
    }
