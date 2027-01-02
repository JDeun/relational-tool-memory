"""Same R7623 adapter, with or without an auxiliary loss on individual calls."""

import rtm_repair_memojoin_layer as old
import torch
from torch.nn import functional as F

MODES = (*old.MODES, "noaux")


def side_logits(evidence):
    # Shared metric, before the answer orientation is applied to the right edit.
    return 16 * evidence[..., 2:].sum(-1)


def losses(tail, rec, net, x, orientation, label, first, mode):
    a, b, z = net(rec["h"], x, orientation)
    destination = "internal" if mode == "noaux" else mode
    y = old.render(tail, rec, destination, *(a + b).unbind(1))
    if destination != "bilinear":
        y = y - tail.project(rec["replayed"])
    pair = F.cross_entropy(y, label)
    side = F.binary_cross_entropy_with_logits(side_logits(z), first)
    return torch.stack([pair if mode == "noaux" else pair + side, pair, side])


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
        net = old.Join(rec["h"].shape[1], x.shape[-1], split).to(x.device)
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
    noaux = old.render(tail, rec, "internal", *(a + b).unbind(1))
    side = torch.stack([side_logits(z), side_logits(baseline)])
    return torch.cat([logits, noaux[None]]), steps, z, side
