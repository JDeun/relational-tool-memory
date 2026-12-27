"""MOUNTAINGEM. Fit the axes jointly or only adapt the two conditional directions."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_mountainstar as h
import torch
from rtm_repair_memodaydory_mountainstar import A, B, D, m, q, s
from torch import nn
from torch.nn import functional as F

SEEDS = range(28301001, 28301009)
MODES = ("adapter", "partial", "tune", "native", "seeded", "generic", "late")
CANDIDATES = ("adapter", "native")


class Data(NamedTuple):
    x: torch.Tensor
    o: torch.Tensor
    r: torch.Tensor
    memory: torch.Tensor
    features: torch.Tensor


def create(d, log, p):
    mask = F.one_hot(log.actions.clamp_min(0), 5) * (log.actions >= 0)[..., None]
    features = torch.cat((d.n, (mask * log.received[..., None]).sum(1), mask.sum(1)), 1)
    return Data(d.x, d.o, m.route(d, p.law), m.belief(d, log, p.law), features)


class Reader(nn.Module):
    def __init__(self, p, mode, initial):
        super().__init__()
        self.mode = mode
        joint = mode in ("native", "seeded")
        self.core = nn.Parameter(
            (initial[0] if joint else p.axes[0]).clone(),
            requires_grad=mode != "adapter",
        )
        self.side = nn.Parameter(
            (initial[1:] if mode == "native" else p.axes[1:]).clone()
        )
        self.weights = nn.Parameter(torch.tensor([A, B, -(B**2)], dtype=D))
        self.temps = nn.Parameter(
            torch.zeros(2, dtype=D), requires_grad=mode not in ("adapter", "partial")
        )
        if mode == "generic":
            self.store = nn.Sequential(
                nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 3)
            ).double()

    def axes(self):
        u = F.normalize(self.core, dim=0)
        z = self.side - (self.side @ u)[:, None] * u
        return torch.cat((u[None], F.normalize(z, dim=1)))

    def plain(self, x, r):
        logit = 2 * self.weights[0] * (x @ F.normalize(self.core, dim=0))
        return s.combine(logit.sigmoid().unsqueeze(-1), r).squeeze(-1)

    def read(self, d, kind="inside"):
        a, b, f = self.weights
        rtemp, mtemp = self.temps.exp()
        r = (d.r.atanh() * rtemp).tanh()
        mem = self.store(d.features) if self.mode == "generic" else d.memory.log()
        w = (mem * mtemp).softmax(-1)
        if kind == "uniform":
            w = torch.ones_like(w) / 3
        o = -d.o if kind == "inverse" else d.o
        if kind == "removed":
            b, f = 0 * b, 0 * f
        z = h.project(d.x, self.axes())
        if kind == "expanded":
            return h.expanded(z, o, r, w, a, b, f), ()
        state = h.hidden(z, o, a, b)
        den, num = h.components(state, r, f)
        mix = w if self.mode == "late" else (w * den) / (w * den).sum(1, keepdim=True)
        out = (1 + ((num / den) * mix).sum(1)) / 2
        return out, (w, state, mix, r)


def train(model, plain, data, y):
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    batches = iter(Data(*vs) for vs in zip(*(a.split(256) for a in data), strict=True))
    labels = iter(y.split(256))
    base = q.chunks(plain)
    joint = model.mode in ("native", "seeded")
    schedule = [1, 0, 1, 0, 0] * 32 if joint else [0] * 96
    original = model.core.detach().clone()
    total = 0
    for typical in schedule:
        opt.zero_grad(set_to_none=True)
        if typical:
            a = next(base)
            z, target = model.plain(a.x, a.mean), a.y
        else:
            z = model.read(next(batches))[0]
            target = next(labels)
        F.binary_cross_entropy(z, target).backward()
        total += sum(p.numel() for p in model.parameters() if p.grad is not None)
        opt.step()
    if model.mode == "adapter":
        assert torch.equal(original, model.core)
    return {
        "updates": total,
        "batches": len(schedule),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "weights": model.weights.detach().tolist(),
    }


def revision(net, d, log, p):
    def run(obj):
        prob, state = net.read(create(obj, log, p))
        return *state, prob, prob > 0.5

    bad = h.disturb(d)
    first = run(bad)
    clean = run(d)
    assert all(torch.equal(a[1::2], z[1::2]) for a, z in zip(first, clean, strict=True))
    for ref in (clean, first, clean):
        bad = h.disturb(bad)
        assert all(torch.equal(a, z) for a, z in zip(ref, run(bad), strict=True))
    return first[-2], clean[-2]


@torch.no_grad()
def evaluate(models, p, d, log, t):
    data = create(d, log, p)
    out = {k: model.read(data)[0] for k, model in models.items()}
    out["direct"] = h.direct(d, p, data.memory)
    out["core"] = s.combine(
        (2 * A * (d.x @ p.axes[0])).sigmoid()[..., None], data.r
    ).squeeze(-1)
    rows = {}
    for arm in CANDIDATES:
        net = models[arm]
        pred = out.copy()
        bad, good = revision(net, d, log, p)
        assert torch.equal(good, pred[arm])
        for k in ("uniform", "inverse", "removed", "expanded"):
            pred[k] = net.read(data, k)[0]
        err = h.agree(good, pred["expanded"])
        rows[arm] = s.grade(
            {k: z.reshape(-1, 2) for k, z in pred.items()},
            {arm: bad.view(-1, 2)},
            t.y.view(-1, 2),
            err,
            arm,
        )
    return rows


def wiring(seed):
    axes, plain, p = h.prepare(seed)
    d, log, t, _, _ = h.episode(seed + 3000, 12288, axes, p, h.LAWS["usual"])
    rel = create(d, log, p)
    initial = torch.linalg.qr(torch.randn(8, 3, dtype=D))[0].T
    nets = {k: Reader(p, k, initial) for k in MODES}
    meta = {}
    for k, net in nets.items():
        meta[k] = train(net, plain, rel, t.y)
        meta[k]["cosines"] = (net.axes().detach() * axes).sum(1).tolist()
    rows = {}
    with torch.no_grad():
        base = q.plain(seed + 4000, 1024, axes[0])
        plain_out = {k: net.plain(base.x, base.mean) for k, net in nets.items()}
        plain_out["core"] = s.combine(
            (2 * A * (base.x @ p.axes[0])).sigmoid()[..., None], base.mean
        ).squeeze(-1)
        rows["plain"] = {k: s.grade(plain_out, {}, base.y, 0.0, k) for k in CANDIDATES}
        for j, (name, law) in enumerate(h.LAWS.items()):
            d, log, t, _, _ = h.episode(seed + 20000 + 1000 * j, 1024, axes, p, law)
            rows[name] = evaluate(nets, p, d, log, t)
    return {"seed": seed, "rows": rows, "fit": meta}


def assess(wires, arm):
    test = {
        k: s.summary([z["rows"][k][arm] for z in wires], arm)
        for k in ("plain", *h.LAWS)
    }
    base = test["plain"]
    keep = (
        base["arms"]["core"]["correct"] - base["arms"][arm]["correct"]
        <= 0.005 * base["n"]
    )
    wins = {
        key: all(s.robust(test[name], key) for name in h.LAWS)
        for key in test["usual"]["arms"]
        if key != arm
    }
    return {
        "test": test,
        "beats": wins,
        "preserved": keep,
        "candidate": keep and all(wins.values()),
        "restored": True,
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    return {"wires": wires, **{k: assess(wires, k) for k in CANDIDATES}}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
