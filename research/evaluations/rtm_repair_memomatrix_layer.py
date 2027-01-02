"""Past receipts, learned profile associations and a prediction-error update."""

import torch
from torch import nn
from torch.nn import functional as F

SEED = 837703
STEPS = 768
BATCH = 192
PATHS = ("internal", "external", "direct")
ARMS = (*PATHS, "off", "noEpisode", "noRelation", "fixed")


def rms(x):
    return x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


class Memory(nn.Module):
    """Fit pairwise compatibility scores. Never receive provider or exception labels."""

    def __init__(self):
        super().__init__()
        self.match = nn.Parameter(torch.zeros(4, 4))
        self.observe = nn.Parameter(torch.zeros(4, 4))
        self.decay = nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1))
        self.encode = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 4))

    def forward(self, a, h, probe, answer, item, mode="joint"):
        if mode not in ("joint", "noEpisode", "noRelation", "fixed"):
            raise ValueError("Invalid memory path")
        row = torch.arange(len(a), device=a.device)
        # a [batch, provider, product, day]. Same compatibility for all products.
        past = ((h @ self.match)[:, None] * a).sum((-1, -2))
        old = past.softmax(-1)
        at_probe = a[row, :, probe]
        expected = (old[:, :, None] * at_probe).sum(1)
        target = a[row, :, item]
        observed = answer.sum(-1, keepdim=True)
        surprise = (answer - expected).abs().sum(-1, keepdim=True) * observed * 0.5
        same = (answer * h[row, probe]).sum(-1, keepdim=True)
        evidence = torch.cat([observed, surprise, same], -1)
        gate = 1 - observed * torch.sigmoid(self.decay(evidence))
        if mode == "fixed":
            gate = torch.ones_like(gate)
        update = (at_probe * (answer @ self.observe)[:, None]).sum(-1)
        new = (gate * past + update).softmax(-1)
        before = (old[:, :, None] * target).sum(1)
        after = (new[:, :, None] * target).sum(1)
        individual = h[row, item]
        if mode == "noEpisode":
            individual = torch.zeros_like(individual)
        elif mode == "noRelation":
            before = torch.zeros_like(before)
            after = torch.zeros_like(after)
        # Read the individual slot and two snapshots of the relational slot per day.
        code = torch.cat(
            [
                torch.stack([individual, before, after], -1),
                evidence[:, None].expand(-1, 4, -1),
            ],
            -1,
        )
        return self.encode(code), torch.cat([gate, old, new, evidence], -1)


class Adapter(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.memory = Memory()
        self.condition = nn.Linear(width, 16, bias=False)
        self.write = nn.Linear(16, width, bias=False)
        nn.init.normal_(self.write.weight, std=0.02)

    def forward(self, inputs, h, mode="joint"):
        code, trace = self.memory(*inputs, mode=mode)
        context = self.condition(h / rms(h))
        return self.write(
            torch.tanh(code.flatten(1)) * (1 + 0.25 * torch.tanh(context))
        ), trace


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = Memory()
        self.read = nn.Linear(4, 1, bias=False)

    def forward(self, inputs):
        code, trace = self.memory(*inputs)
        return self.read(code).squeeze(-1), None, trace


def response(net, tail, rec, inputs, path, mode="joint"):
    if path == "direct":
        return net(inputs)
    h = rec["h"]
    z, trace = net(inputs, h, mode)
    if path == "internal":
        delta = rms(h) * z
        logits = tail.project(tail.replay(h + delta, rec["skip"], rec["aux"]))
    elif path == "external":
        # Match the forward compute and differentiate through the same fixed readout.
        final = tail.replay(h, rec["skip"], rec["aux"])
        delta = rms(final) * z
        logits = tail.external(final, delta)
    else:
        raise ValueError("Unknown path")
    return logits, delta, trace


def dataset(d, device, train):
    keys = ("trainA", "trainH", "trainY") if train else ("a", "h")
    values = [torch.as_tensor(d[key], device=device, dtype=torch.long) for key in keys]
    eye = torch.eye(4, device=device)
    return (eye[values[0]], eye[values[1]], *values[2:])


def inputs(data, row, probe, branch, item):
    # 0 is no receipt. A later correction replaces the stale branch entirely.
    return (
        data[0][row],
        data[1][row],
        probe,
        (branch[:, None] == torch.arange(1, 5, device=row.device)).float(),
        item,
    )


def pick(rec, prompt):
    return {k: v[prompt] for k, v in rec.items()}


def fit(path, tail, rec, data):
    a, _, y = data
    torch.manual_seed(SEED)
    net = (Direct() if path == "direct" else Adapter(tail.width)).to(a.device)
    # Every arm receives exactly the same observations in exactly the same order.
    gen = torch.Generator(device=a.device).manual_seed(SEED)
    schedule = torch.rand((STEPS, 5, BATCH), generator=gen, device=a.device)
    opt = torch.optim.AdamW(
        [
            {"params": list(net.memory.parameters()), "lr": 0.025},
            {
                "params": [
                    v for k, v in net.named_parameters() if not k.startswith("memory.")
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
            if step in (512, 704):
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            row = (draw[0] * len(a)).long()
            probe = (draw[1] * 2).long()
            branch = (y[row, probe] + 1) * (draw[2] > 0.2)
            item = 2 + (draw[3] * 6).long()
            prompt = item - 2 + 6 * (draw[4] > 0.5)
            args = inputs(data, row, probe, branch, item)
            sub = {} if path == "direct" else pick(rec, prompt)
            opt.zero_grad(set_to_none=True)
            logits, _, _ = response(net, tail, sub, args, path)
            loss = F.cross_entropy(logits, y[row, item])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)
