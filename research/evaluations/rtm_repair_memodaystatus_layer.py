"""Learn two edits from signed observations without computing the policy answer."""

import math

import rtm_repair_memodayscope_layer as scope
import torch
from rtm_repair_memodaystatus_data import GRID
from rtm_repair_memomatrix_layer import pick, rms
from torch import nn
from torch.nn import functional as F


def intervene(tail, rec, w, status):
    # No date candidates or policy classification enter either intervention.
    step = status @ w
    a, delta = scope.source_logits(tail, rec, step)
    b, _ = scope.source_logits(tail, rec, -step)
    return scope.contrast(a, b), torch.stack((a, b), dim=1), delta


def direct(h, center, w, status):
    a = h.float() - center
    signed = (a / rms(a)) @ w.T / math.sqrt(h.shape[1])
    return (signed * status).sum(1)


def fit(tail, rec, targets, seed, mode):
    h = rec["h"]
    if (
        mode not in ("internal", "matched")
        or targets.shape != (128, 4)
        or not (targets.abs() == 1).all()
        or h.shape != (128, tail.width)
    ):
        raise ValueError("Expected 128 notices with one sign for each status")
    center = h.float().mean(0)
    signs = h.new_tensor(GRID)
    torch.manual_seed(seed)
    w = nn.Parameter(torch.randn((2, tail.width), device=h.device) * 0.01)
    opt = torch.optim.AdamW([w], lr=0.004, weight_decay=0.01, foreach=False)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(512, (384, 128), generator=generator).to(h.device)
    history = []
    with torch.enable_grad():
        for t, batch in enumerate(ids):
            if t in (256, 352):
                opt.param_groups[0]["lr"] *= 0.35
            i, s = batch // 4, batch % 4
            if mode == "internal":
                z = intervene(tail, pick(rec, i), w, signs[s])[0]
            else:
                z = direct(h[i], center, w, signs[s])
            loss = F.binary_cross_entropy_with_logits(z, (targets[i, s] > 0).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(loss.detach())
    return w.detach(), torch.stack(history)


def compiled(basis, signs):
    return (
        torch.where(signs[:, 0] == signs[:, 1], basis[:, 0], basis[:, 1]) * signs[:, 0]
    )


def grid_scores(tail, a, center, internal, matched):
    h = a["h"]
    scores, linear, logits = [], [], []
    for row in GRID:
        s = h.new_tensor(row).expand(len(h), 2)
        z, values, _ = intervene(tail, a, internal, s)
        scores.append(z)
        logits.append(values)
        linear.append(direct(h, center, matched, s))
    return torch.stack(scores, 1), torch.stack(linear, 1), torch.stack(logits, 1)
