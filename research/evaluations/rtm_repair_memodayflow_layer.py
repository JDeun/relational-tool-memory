"""Causal, outcome-conditioned trust state above a frozen two-receipt memory."""

import torch
from rtm_repair_memomatrix_layer import pick, rms
from torch import nn
from torch.nn import functional as F

SEED = 844605
STEPS = 512
BATCH = 8
PATHS = ("internal", "external", "direct")
MODES = ("reset", "noFeedback", "wrong", "noEpisode", "noRelation")


def slots(args, trace):
    """Recover Revision's three day slots and final within-order state."""
    a, h, _, _, item = args
    row = torch.arange(len(a), device=a.device)
    if trace.shape != (len(a), 30):
        raise ValueError("Unexpected two-step memory trace")
    target = a[row, :, item]
    individual = h[row, item]
    before = (trace[:, :4, None] * target).sum(1)
    after = (trace[:, 18:22, None] * target).sum(1)
    return torch.cat(
        (
            torch.stack((individual, before, after), dim=-1),
            trace[:, None, 22:].expand(-1, 4, -1),
        ),
        dim=-1,
    )


class Flow(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gru = nn.GRU(15, 16, batch_first=True)
        self.encode = nn.Sequential(nn.Linear(27, 32), nn.SiLU(), nn.Linear(32, 4))
        self.condition = nn.Linear(width, 16, bias=False)
        self.write = nn.Linear(16, width, bias=False)
        nn.init.normal_(self.write.weight, std=0.02)

    def history(self, x, previous, mode):
        """At t the update is from slots t-1 and the day released at t."""
        b, length = x.shape[:2]
        zero = x.new_zeros((b, 1, 16))
        if mode == "reset" or length == 1:
            return zero.expand(-1, length, -1)
        past = x[:, :-1]
        day = previous[:, 1:]
        if mode == "wrong":
            day = (day + 1) % 4
        observed = (day[..., None] == torch.arange(4, device=x.device)).to(x.dtype)
        if mode == "noFeedback":
            observed = torch.zeros_like(observed)
        truth = (past * observed[..., None]).sum(2)
        personal, before, after = past[..., :3].unbind(-1)
        agreement = torch.stack(
            [
                (personal * before).sum(-1),
                (personal * after).sum(-1),
                (before * after).sum(-1),
                observed.sum(-1),
            ],
            dim=-1,
        )
        # The local two-receipt state is visible even when feedback is withheld.
        update = torch.cat([truth[..., :3], past[:, :, 0, 3:], agreement], dim=-1)
        state, _ = self.gru(update)
        return torch.cat((zero, state), dim=1)

    def encode_order(self, x, previous, mode="joint"):
        if mode not in ("joint", *MODES):
            raise ValueError("Unknown intervention")
        state = self.history(x, previous, mode)
        current = x.clone()
        if mode == "noEpisode":
            current[..., 0] = 0
        elif mode == "noRelation":
            current[..., 1:3] = 0
        raw = torch.cat([current, state[:, :, None, :].expand(-1, -1, 4, -1)], -1)
        return self.encode(raw).reshape(-1, 16), state

    def edit(self, code, h):
        return self.write(
            torch.tanh(code) * (1 + 0.25 * torch.tanh(self.condition(h / rms(h))))
        )


def read(net, tail, sub, code, path):
    z = net.edit(code, sub["h"])
    if path == "internal":
        delta = rms(sub["h"]) * z
        hidden = tail.replay(sub["h"] + delta, sub["skip"], sub["aux"])
        return tail.project(hidden), delta
    delta = rms(sub["final"]) * z
    if path == "external":
        return tail.external(sub["final"], delta), delta
    if path == "direct":
        return tail.project(delta), delta
    raise ValueError("Invalid path")


def fit(path, tail, rec, training):
    x, previous, ids, y = training
    torch.manual_seed(SEED)
    net = Flow(tail.width).to(x.device)
    gen = torch.Generator(device=x.device).manual_seed(SEED)
    batches = torch.randint(len(x), (STEPS, BATCH), generator=gen, device=x.device)
    opt = torch.optim.AdamW(
        [
            {
                "params": list(net.gru.parameters()) + list(net.encode.parameters()),
                "lr": 0.012,
            },
            {
                "params": list(net.condition.parameters())
                + list(net.write.parameters()),
                "lr": 0.003,
            },
        ],
        weight_decay=0.01,
        foreach=False,
    )
    losses = []
    with torch.enable_grad():
        for step, idx in enumerate(batches):
            if step in (352, 464):
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            opt.zero_grad(set_to_none=True)
            code, _ = net.encode_order(x[idx], previous[idx])
            sub = pick(rec, ids[idx].reshape(-1))
            logits, _ = read(net, tail, sub, code, path)
            loss = F.cross_entropy(logits, y[idx].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)
