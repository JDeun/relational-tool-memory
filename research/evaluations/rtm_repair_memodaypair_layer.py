"""Two interventions. Update provider beliefs and a separate exception state."""

import rtm_repair_memomatrix_layer as base
import torch
from torch import nn
from torch.nn import functional as F

SEED = 838305
STEPS = 1024
BATCH = 192
PATHS, ARMS = base.PATHS, base.ARMS
response, pick = base.response, base.pick


class Revision(nn.Module):
    """Distinct effects of disagreement with a provider and with an individual SKU."""

    def __init__(self):
        super().__init__()
        self.match = nn.Parameter(torch.zeros(4, 4))
        self.observe = nn.Parameter(torch.zeros(4, 4))
        self.decay = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1))
        self.revise = nn.GRUCell(5, 8)
        self.encode = nn.Sequential(nn.Linear(11, 24), nn.SiLU(), nn.Linear(24, 4))

    def forward(self, a, h, probes, answers, item, mode="joint"):
        if mode not in ("joint", "noEpisode", "noRelation", "fixed"):
            raise ValueError("Invalid memory path")
        rows = torch.arange(len(a), device=a.device)
        past = ((h @ self.match)[:, None] * a).sum((-1, -2))
        old = past.softmax(-1)
        state = past.new_zeros(len(a), 8)
        current = past
        trace = [old]
        for probe, answer in zip(probes.unbind(1), answers.unbind(1), strict=True):
            at = a[rows, :, probe]
            previous = h[rows, probe]
            present = answer.sum(-1, keepdim=True)
            predicted = (current.softmax(-1)[:, :, None] * at).sum(1)
            original = (old[:, :, None] * at).sum(1)
            evidence = torch.cat(
                [
                    x.sum(-1, keepdim=True)
                    for x in (
                        0.5 * (answer - predicted).abs(),
                        answer * previous,
                        original * previous,
                        answer * original,
                        previous * predicted,
                    )
                ],
                -1,
            )
            state = state + present * (self.revise(evidence, state) - state)
            gate = 1 - present * torch.sigmoid(self.decay(evidence))
            if mode == "fixed":
                gate = torch.ones_like(gate)
            update = (at * (answer @ self.observe)[:, None]).sum(-1)
            current = gate * current + update
            trace.extend((gate, current.softmax(-1), state))
        target = a[rows, :, item]
        before = (old[:, :, None] * target).sum(1)
        after = (current.softmax(-1)[:, :, None] * target).sum(1)
        individual = h[rows, item]
        if mode == "noEpisode":
            individual = torch.zeros_like(individual)
        elif mode == "noRelation":
            before = torch.zeros_like(before)
            after = torch.zeros_like(after)
        code = torch.cat(
            [
                torch.stack([individual, before, after], -1),
                state[:, None].expand(-1, 4, -1),
            ],
            -1,
        )
        return self.encode(code), torch.cat(trace, -1)


def dataset(d, device, train):
    keys = ("trainFirst", "trainSecond") if train else ("first", "second")
    first, second = (
        torch.as_tensor(d[k], device=device, dtype=torch.long) for k in keys
    )
    return (*base.dataset(d, device, train), first, second)


def inputs(data, row, branch, item):
    # 0 no call, 1+r one call, 5+4*r+s two. Unused receipt slots are zero.
    first, second = data[-2:]
    r = torch.where(branch >= 5, (branch - 5) // 4, (branch - 1).clamp_min(0))
    probes = torch.stack([first[row], second[row, r]], 1)
    values = torch.stack([r, (branch - 5) % 4], 1)
    present = torch.stack([branch > 0, branch >= 5], 1)
    answer = (values[:, :, None] == torch.arange(4, device=row.device)) & present[
        :, :, None
    ]
    return data[0][row], data[1][row], probes, answer.float(), item


def fit(path, tail, rec, data):
    a, _, y, first, second = data
    torch.manual_seed(SEED)
    net = base.Direct() if path == "direct" else base.Adapter(tail.width)
    net.memory = Revision()
    net = net.to(a.device)
    gen = torch.Generator(device=a.device).manual_seed(SEED)
    schedule = torch.rand((STEPS, 4, BATCH), generator=gen, device=a.device)
    opt = torch.optim.AdamW(
        [
            {"params": list(net.memory.parameters()), "lr": 0.018},
            {
                "params": [
                    p for k, p in net.named_parameters() if not k.startswith("memory.")
                ],
                "lr": 0.015 if path == "direct" else 0.003,
            },
        ],
        weight_decay=0.01,
        foreach=False,
    )
    losses = []
    with torch.enable_grad():
        for step, draw in enumerate(schedule):
            if step in (704, 928):
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            row = (draw[0] * len(a)).long()
            r = y[row, first[row]]
            s = y[row, second[row, r]]
            branch = torch.where(
                draw[1] > 0.4, 5 + 4 * r + s, (1 + r) * (draw[1] > 0.1)
            )
            item = 4 + (draw[2] * 4).long()
            prompt = item - 2 + 6 * (draw[3] > 0.5)
            args = inputs(data, row, branch, item)
            sub = {} if path == "direct" else pick(rec, prompt)
            opt.zero_grad(set_to_none=True)
            logits, _, _ = response(net, tail, sub, args, path)
            loss = F.cross_entropy(logits, y[row, item])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)
