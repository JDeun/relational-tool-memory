"""Train on the joint effect of the two writes in one prompt."""

import rtm_repair_memosymmetry_layer as source
import torch
from torch.nn import functional as F

Joint, old, prior = source.Joint, source.old, source.prior
MODES = old.MODES


def triple(tail, rec, mode, pair):
    left, right = pair.unbind(1)
    zero = torch.zeros_like(left)
    return tuple(
        old.render(tail, rec, mode, a, b)
        for a, b in ((left, right), (left, zero), (zero, right))
    )


def contrast(tail, rec, mode, pair):
    if mode == "bilinear":
        return old.render(tail, rec, mode, *pair.unbind(1))
    both, left, right = triple(tail, rec, mode, pair)
    return both - left - right + tail.project(rec["replayed"])


def losses(tail, rec, net, x, orientation, label, first, mode):
    a, b, z = net(rec["h"], x, orientation)
    y = contrast(tail, rec, mode, a + b)
    pair = F.cross_entropy(y, label)
    side = F.binary_cross_entropy_with_logits(prior.side_logits(z), first)
    penalty = source.disagreement(y)
    return torch.stack((pair + side + penalty, pair, side, penalty))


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
            ix = batches[step % 4]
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


def restore(state, width, features, split, device):
    models = []
    for mode in MODES:
        m = Joint(width, features, split)
        tensors = {
            k: torch.as_tensor(state[mode + "_" + k.replace(".", "_")])
            for k in m.state_dict()
        }
        m.load_state_dict(tensors, strict=True)
        models.append(m.to(device).eval().requires_grad_(False))
    return models


def paths(tail, rec, nets, x, orientation):
    if len(nets) != 6:
        raise ValueError("Expected two sets of three adapters")
    edited = []
    steps = []
    signals = []
    sides = []
    linear = []
    checks = []
    for k, net in enumerate(nets):
        a, b, z = net(rec["h"], x, orientation)
        pair = a + b
        if k % 3 == 2:
            linear.append(contrast(tail, rec, "bilinear", pair))
        else:
            edited.extend(triple(tail, rec, MODES[k % 3], pair))
        if k % 3 == 0:
            l, r = pair.unbind(1)
            steps.append(torch.stack([l + r, l, r]))
            signals.append(z)
            sides.append(prior.side_logits(z))
            if k == 0:
                checks.extend(triple(tail, rec, "internal", a))
            else:
                checks.extend(
                    old.render(tail, rec, "internal", *v.unbind(1)) for v in (a, b)
                )
    return (
        torch.stack(edited + linear + checks),
        torch.stack(steps),
        torch.stack(signals),
        torch.stack(sides),
    )
