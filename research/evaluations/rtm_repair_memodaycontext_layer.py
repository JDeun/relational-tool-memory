"""Train the same text gate at three readout sites on the same schedule."""

import torch
from rtm_repair_memomatrix_layer import pick, rms
from torch import nn
from torch.nn import functional as F

PATHS = ("internal", "external", "direct", "binary")
STEPS = 384
BATCH = 128


class Binding(nn.Module):
    def __init__(self, width, binary=False):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, 1))
        if not binary:
            self.write = nn.Linear(8, width, bias=False)
            nn.init.normal_(self.write.weight, std=0.01)

    def score(self, h):
        return self.gate(h).squeeze(-1)


def centered(train, h):
    z = h.float() - train.float().mean(0)
    return z / rms(z)


def combine(score, slots, mode="joint"):
    a, b = slots.unbind(1)
    weight = score.sigmoid()[:, None]
    if mode == "noEpisode":
        a = torch.zeros_like(a)
    elif mode == "noRelation":
        b = torch.zeros_like(b)
    elif mode == "fixed":
        weight = torch.full_like(weight, 0.5)
    elif mode != "joint":
        raise ValueError("Unknown memory intervention")
    return weight * a + (1 - weight) * b


def response(net, tail, sub, score, slots, path, mode="joint"):
    code = combine(score, slots, mode)
    z = net.write(code)
    h = sub["h"]
    if path == "internal":
        delta = rms(h) * z
        final = tail.replay(h + delta, sub["skip"], sub["aux"])
        logits = tail.project(final)
    elif path == "external":
        final = tail.replay(h, sub["skip"], sub["aux"])
        delta = rms(final) * z
        logits = tail.external(final, delta)
    elif path == "direct":
        # Same number of learned weights. No residual or model edit.
        delta = rms(sub["final"]) * z
        logits = tail.project(delta)
    else:
        raise ValueError("Unknown writing path")
    return logits, delta, code


def schedule(seed, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(128 * 32, (STEPS, BATCH), generator=g).to(device)


def fit(seed, path, tail, train, x, pair, y):
    if (
        path not in PATHS
        or x.shape != (128, tail.width)
        or y.shape != (128, 32)
        or pair.shape != (32, 2)
    ):
        raise ValueError("Training views only")
    labels = y == pair[None, :, 0]
    if not torch.equal(~labels, y == pair[None, :, 1]):
        raise ValueError("Ambiguous training outcome")
    slots = torch.eye(8, device=x.device)[pair]
    torch.manual_seed(seed)
    net = Binding(tail.width, path == "binary").to(x.device)
    params = [{"params": net.gate.parameters(), "lr": 0.0015}]
    if path != "binary":
        params.append({"params": net.write.parameters(), "lr": 0.004})
    opt = torch.optim.AdamW(params, weight_decay=0.01, foreach=False)
    losses = []
    with torch.enable_grad():
        for step, ix in enumerate(schedule(seed, x.device)):
            if step in (256, 352):
                for group in opt.param_groups:
                    group["lr"] *= 0.35
            p = ix // 32
            o = ix % 32
            score = net.score(x[p])
            if path == "binary":
                loss = F.binary_cross_entropy_with_logits(score, labels[p, o].float())
            else:
                logits, _, _ = response(
                    net, tail, pick(train, p), score, slots[o], path
                )
                loss = F.cross_entropy(logits, y[p, o])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)


@torch.no_grad()
def predict(net, tail, rec, score, pair, path, mode="joint"):
    slots = torch.eye(8, device=pair.device)[pair]
    values, codes = [], []
    for index in torch.arange(len(score) * len(pair), device=pair.device).split(512):
        p = index // len(pair)
        logits, _, code = response(
            net, tail, pick(rec, p), score[p], slots[index % len(pair)], path, mode
        )
        values.append(logits)
        codes.append(code)
    shape = (len(score), len(pair), 8)
    return torch.cat(values).view(shape), torch.cat(codes).view(shape)
