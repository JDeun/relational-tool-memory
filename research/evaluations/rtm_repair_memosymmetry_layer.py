"""Train on display groups without averaging test-time option orders."""

import rtm_repair_memonumeric_layer as prior
import torch
from torch.nn import functional as F

Joint, old = prior.Joint, prior.old
MODES = (*old.MODES, "rotate", "fixed")


def disagreement(y):
    if y.ndim != 2 or y.shape[1] != 2 or y.shape[0] % 4:
        raise ValueError("Need four ordered displays per question")
    score = torch.tanh((y[:, 0] - y[:, 1]) * 0.5).reshape(-1, 4)
    aligned = torch.stack([score[:, 0], -score[:, 1], -score[:, 2], score[:, 3]], 1)
    return (aligned - aligned.mean(1, keepdim=True)).square().mean()


def losses(tail, rec, net, x, orientation, label, first, mode):
    a, b, z = net(rec["h"], x, orientation)
    destination = "internal" if mode in ("rotate", "fixed") else mode
    y = old.render(tail, rec, destination, *(a + b).unbind(1))
    if destination != "bilinear":
        y = y - tail.project(rec["replayed"])
    pair = F.cross_entropy(y, label)
    side = F.binary_cross_entropy_with_logits(prior.side_logits(z), first)
    penalty = disagreement(y) if mode in old.MODES else y.new_zeros(())
    return torch.stack([pair + side + penalty, pair, side, penalty])


def fit(tail, rec, x, orientation, label, first, mode, split, batches):
    if (
        len(x) != 4096
        or label.shape != (4096,)
        or first.shape != (4096, 2)
        or len(rec["h"]) != len(x)
        or mode not in MODES
        or batches.shape != (5, 1024)
    ):
        raise ValueError("Invalid development budget")
    torch.manual_seed(old.SEED)
    with torch.enable_grad():
        net = Joint(rec["h"].shape[1], x.shape[-1], split).to(x.device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        trace = []
        for step in range(old.STEPS):
            ix = batches[4 if mode == "fixed" else step % 4]
            batch = {
                name: rec[name].index_select(0, ix)
                for name in ("h", "skip", "aux", "replayed")
            }
            opt.zero_grad(set_to_none=True)
            loss = losses(
                tail,
                batch,
                net,
                x.index_select(0, ix),
                orientation[ix],
                label[ix],
                first[ix],
                mode,
            )
            loss[0].backward()
            opt.step()
            trace.append(loss.detach())
        curve = torch.stack(trace)
    if not torch.isfinite(curve).all():
        raise ValueError("Nonfinite loss")
    return net.eval().requires_grad_(False), curve


def paths(tail, rec, nets, x, orientation):
    if len(nets) != 5:
        raise ValueError("Expected five matched fits")
    logits, steps, z, side = prior.paths(tail, rec, nets[:4], x, orientation)
    a, b, _ = nets[4](rec["h"], x, orientation)
    fixed = old.render(tail, rec, "internal", *(a + b).unbind(1))
    return torch.cat([logits, fixed[None]]), steps, z, side
