"""R5979/80. Two independent linear writes, bound by the frozen final layer."""

from time import perf_counter

import numpy as np
import rtm_clause_memory as memory
import rtm_context_bind as tail
import torch
from torch import nn

ARMS = ("joint", "episode", "relation", "off", "role", "event")
STEPS = 48
SEED = 5976
RATE = 0.04


def balance(y):
    m = y[..., 0] - y[..., 1]
    return (m[..., 0] - m[..., 1]) / 2


def external_input(axes, raw):
    # External comparator gets both memory scores and the original margin.
    z = raw / torch.sqrt(torch.mean(raw[:64] ** 2))
    return torch.cat((axes, z[:, None]), -1)


def target():
    return torch.tensor([1.0, -1.0, -1.0, 1.0]).repeat(16)


def train_external(features, width):
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1))
    opt = torch.optim.Adam(model.parameters(), lr=RATE)
    losses = []
    for _ in range(STEPS):
        opt.zero_grad()
        margin = model(features[:64]).flatten()
        loss = nn.functional.softplus(-target() * margin).mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("Unstable external loss")
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with torch.no_grad():
        return {
            "external": model(features).flatten().numpy(),
            "externalLoss": np.asarray(losses),
            **{
                "ext_" + k.replace(".", "_"): z.numpy()
                for k, z in model.state_dict().items()
            },
        }


class TwoWrites:
    def __init__(self, net, name, x, m):
        self.text = net.model.language_model
        self.name = name
        self.x, self.r, self.g = (
            torch.from_numpy(x[k]).float() for k in ("mlpInput", "residual", "gate")
        )
        self.norm = torch.linalg.vector_norm(self.x, dim=-1)
        self.ids = m["question"]["tokenIds"]
        self.cap = m["question"]["softcap"]
        self.head = net.lm_head.weight[self.ids].detach().double().T
        self.order = torch.tensor([1.0, -1.0])
        self.raw = torch.from_numpy(x["logits"]).double()

    def shifted(self, axes, dirs, sign):
        # ax shape (..., notices, 2); the only write is an additive sum.
        n = axes.shape[-2]
        role = axes[..., 0, None, None] * dirs[0]
        event = axes[..., 1, None, None] * dirs[1] * self.order[:, None] * sign
        return self.x[:n] + 0.1 * self.norm[:n, :, None] * (role + event)

    def read(self, values):
        n = values.shape[-3]
        h = tail.resume(self.text, values, self.r[:n], self.g[:n], self.name)
        raw = h.double() @ self.head
        return h, self.cap * (raw / self.cap).tanh() if self.cap else raw


def train_inside(w, z):
    torch.manual_seed(SEED)
    weights = nn.Parameter(torch.randn(2, w.x.shape[-1]) * 0.1)
    opt = torch.optim.Adam([weights], lr=RATE)
    signs = torch.tensor([1.0, -1.0])[:, None, None, None]
    losses = []
    for _ in range(STEPS):
        opt.zero_grad()
        directions = nn.functional.normalize(weights, dim=-1)
        y = w.read(w.shifted(z[:64], directions, signs))[1]
        loss = nn.functional.softplus(-target() * signs[:, 0, 0, :] * balance(y)).mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("Unstable internal loss")
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return nn.functional.normalize(weights.detach(), dim=-1), np.asarray(losses)


@torch.no_grad()
def replay(w, axes, dirs):
    joint = axes[:1]
    arms = torch.cat(
        (
            axes,
            torch.zeros_like(joint),
            joint * torch.tensor([1.0, 0.0]),
            joint * torch.tensor([0.0, 1.0]),
        )
    )
    if arms.shape != (6, 192, 2):
        raise ValueError("Missing diagnostic arms")
    states, logits, limit = [], [], []
    for sign in (1, -1, 1):
        values = w.shifted(arms, dirs, sign)
        limit.append(torch.max(torch.linalg.vector_norm(values - w.x, dim=-1) / w.norm))
        h, y = w.read(values)
        states.append(h[0].clone())
        logits.append(y)
    if not torch.equal(states[0], states[-1]) or not torch.equal(logits[0], logits[-1]):
        raise ValueError("Inexact evidence correction")
    y = torch.stack(logits)
    h = torch.stack(states)
    gap = float((y[:, 3] - w.raw).abs().max())
    if (
        gap > 0.001
        or not y.isfinite().all()
        or not h.isfinite().all()
        or max(limit) > 0.20001
    ):
        raise ValueError("Invalid no-write replay or activation cap")
    return values, y, h, gap, float(max(limit))


def evaluate(net, tok, name, x, m):
    begin = perf_counter()
    bank = memory.retrieve(x["record"], x["index"])
    w = TwoWrites(net, name, x, m)
    axes = torch.from_numpy(bank["axes"]).float()
    base = balance(w.raw).float()
    features = external_input(axes[0], base)
    width = (2 * w.x.shape[-1] - 1) // 5
    train = perf_counter()
    external = train_external(features, width)
    inside = perf_counter()
    dirs, trace = train_inside(w, axes[0])
    fitted = perf_counter()
    values, y, h, gap, limit = replay(w, axes, dirs)
    replayed = perf_counter()
    with torch.no_grad():
        subset = np.arange(168, 192)
        rows = values[[3, 0]][:, subset].flatten(1, 2).numpy()
        expected = y[0, [3, 0]][:, subset].flatten(1, 2).numpy()
        checked, errors = tail.live(
            net, tok, x["prompts"][subset].ravel(), rows, expected, w.ids
        )
    return {
        "prepared": train - begin,
        "externalSeconds": inside - train,
        "internalSeconds": fitted - inside,
        "readSeconds": replayed - fitted,
        "width": width,
        "internalParams": int(dirs.numel()),
        "externalParams": 5 * width + 1,
        "trainRows": STEPS * 256,
        "extraRows": 3 * 6 * 384,
        "cap": 0.2,
        "seed": SEED,
        "steps": STEPS,
        "rate": RATE,
        "maxRatio": limit,
        "liveIndices": [int(j + 336) for j in checked],
        "liveErrors": errors,
        "offError": gap,
        "restored": 0,
        "arms": ARMS,
    }, {
        **bank,
        **external,
        "training": trace,
        "directions": dirs.numpy(),
        "state": h.numpy(),
        "original": w.raw.numpy(),
        "logits": y.numpy(),
        "features": features.numpy(),
    }
