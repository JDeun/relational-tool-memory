"""SUNGEM. Preserve three possible inter-command couplings through the reader."""

import copy
import json
from typing import NamedTuple

import rtm_repair_memodaydory_snowcap as m
import torch
from rtm_repair_memodaydory_snowcap import C, D, b, q, s
from torch import nn
from torch.nn import functional as F

SEEDS = range(26301001, 26301009)
TRAIN = ("adapter", "partial", "tune", "native", "generic", "late")
PRICE = 1 / 256


class Data(NamedTuple):
    x: torch.Tensor
    r: torch.Tensor
    memory: torch.Tensor
    features: torch.Tensor
    y: torch.Tensor


def prepare(seed, strength):
    torch.manual_seed(seed)
    axis = s.unit(seed)
    plain = q.plain(seed + 1000, 64 * 128, axis)
    law = m.Law(strength=strength)
    d, ask, _ = m.trial(seed + 2000, 4096, axis, law)
    # The same recorded calibration responses determine all parameters.
    receipts = {}

    def replay(a, j):
        key = (int(a[0]), int(j[0]))
        receipts[key] = ask(a, j)
        return receipts[key]

    p = m.parameters(plain, d, replay)
    v1, v2 = receipts[4, 0], receipts[4, 1]
    rho = p.law.rho
    nz = (v1 * v2).mean().div(rho**2).clamp(0.05, 0.99)
    gamma = (d.o * (d.x @ p.axis).prod(1) * (v1 + v2) / 2).mean() / (
        2 * 1.25**2 * rho * nz
    )
    p = m.Params(p.axis, p.law._replace(strength=float(gamma.clamp(0.05, 2.0))))
    return axis, plain, p


def create(d, log, t, p):
    mass = m.belief(d, log, p.law)
    signed = torch.where(d.o[:, None] > 0, mass, mass[:, [1, 0, 2]])
    take = F.one_hot(log.actions.clamp_min(0), 5) * (log.actions >= 0)[..., None]
    features = torch.cat(
        (d.o[:, None], d.n, (take * log.received[..., None]).sum(1), take.sum(1)), 1
    )
    return Data(d.x, m.route(d, p.law), signed, features, t.y)


def disturb(d):
    n = d.n.clone()
    n[::2, 0] *= -1
    return d._replace(n=n)


def episode(seed, size, axis, p, law):
    d, ask, t = m.trial(seed, size, axis, law)
    log, comp, _ = m.acquire(d, ask, p, PRICE)
    return d, log, t, comp


class Reader(s.Reader):
    def __init__(self):
        super().__init__()
        del self.memory
        self.temp = nn.Parameter(torch.zeros(()))
        self.k = nn.Parameter(torch.randn(16) * 0.25)
        self.v = nn.Parameter(torch.zeros(2, 16))
        self.mixer = nn.Linear(32, 3)
        nn.init.zeros_(self.mixer.weight)
        nn.init.zeros_(self.mixer.bias)
        self.generic = nn.Sequential(nn.Linear(13, 16), nn.Tanh(), nn.Linear(16, 3))

    def plain(self, x, r):
        return s.combine(self.head(self.stem(x)).sigmoid(), r).squeeze(-1)

    def mass(self, data):
        return (
            self.generic(data.features).softmax(-1)
            if hasattr(self, "generic")
            else data.memory
        )

    def base(self, data):
        h = self.stem(data.x)
        cross = (h @ self.k).tanh().flip(-1)
        features = torch.cat((h.prod(1), h.square().sum(1)), 1)
        score = self.mixer(features)
        v = C[:, None] * self.v[0] + C[:, None].square() * self.v[1]
        route = (data.r.atanh() * self.temp.exp()).tanh()
        return h, cross, score, v, route

    def read(self, data, mode="inside"):
        h, cross, score, v, r = self.base(data)
        wt = self.mass(data)
        if mode == "removed_memory":
            wt = torch.ones_like(wt) / 3
        elif mode == "reverse":
            wt = wt[:, [1, 0, 2]]
        if mode == "no_score":
            score = torch.zeros_like(score)
        mix = (wt.log() + score).softmax(-1)
        gain = cross[:, None, :, None]
        if mode == "mean_write":
            code = h + cross[..., None] * (mix @ v)[:, None, :]
            out = s.combine(self.head(code).sigmoid(), r).squeeze(-1)
            return out, (mix, code)
        if mode == "late":
            code = self.head(h)[:, None] + gain * v[:, None, :]
            logits = code
        elif mode == "expanded":
            code = (
                self.head[0](h)[:, None]
                + gain * F.linear(v, self.head[0].weight)[:, None, :]
            )
            logits = self.head[2](code.tanh())
        else:
            if mode == "removed_write":
                v = torch.zeros_like(v)
            code = h[:, None] + gain * v[:, None, :]
            logits = self.head(code)
        experts = s.combine(logits.sigmoid(), r[:, None]).squeeze(-1)
        out = (mix * experts).sum(1)
        return out, (mix, code, score, experts, r)


def fit(start, plain, rel, name):
    net = copy.deepcopy(start)
    if name != "generic":
        del net.generic
    if name == "late":
        net.v = nn.Parameter(torch.zeros(2, 1, dtype=D))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    schedule = (
        [1] * 64 + [0] * 96
        if name in ("adapter", "partial", "tune")
        else [1, 0, 1, 0, 0] * 32
    )
    blocks = iter(Data(*v) for v in zip(*(z.split(256) for z in rel), strict=True))
    normal = q.chunks(plain)
    original = {}
    updates = 0
    for i, std in enumerate(schedule):
        if i == 64 and name in ("adapter", "partial"):
            net.stem.requires_grad_(False)
            if name == "adapter":
                net.head.requires_grad_(False)
            original = {
                k: z.detach().clone()
                for k, z in net.named_parameters()
                if not z.requires_grad
            }
        opt.zero_grad(set_to_none=True)
        if std:
            a = next(normal)
            pred = net.plain(a.x, a.mean)
            target = a.y
        else:
            d = next(blocks)
            pred, _ = net.read(d, "late" if name == "late" else "inside")
            target = d.y
        F.binary_cross_entropy(pred, target).backward()
        updates += sum(z.numel() for z in net.parameters() if z.grad is not None)
        opt.step()
    assert all(torch.equal(net.state_dict()[k], v) for k, v in original.items())
    return net.eval(), {
        "parameters": sum(z.numel() for z in net.parameters()),
        "final_trainable": sum(z.numel() for z in net.parameters() if z.requires_grad),
        "updates": updates,
    }


def change_trace(net, d, log, t, p):
    def once(raw):
        data = create(raw, log, t, p)
        prob, (mix, h, score, read, r) = net.read(data)
        return data.memory, mix, h, score, read, r, prob, prob > 0.5

    err = disturb(d)
    wc = once(err)
    good = once(d)
    fixed = disturb(err)
    undo = disturb(fixed)
    for ref, raw in ((good, fixed), (wc, undo), (good, disturb(undo))):
        assert all(torch.equal(a, b) for a, b in zip(ref, once(raw), strict=True))
    for a, z in zip(wc, good, strict=True):
        assert torch.equal(a[1::2], z[1::2])
    for i in (2, 3, 4, 5):
        assert torch.equal(wc[i], good[i])
    repaired = ((good[0].log() + wc[3]).softmax(-1) * wc[4]).sum(1)
    assert torch.equal(repaired, good[-2])
    return (
        wc[-2],
        good[-2],
        {
            "weights": int((good[1] != wc[1]).any(1).sum()),
            "answers": int((good[-1] != wc[-1]).sum()),
            "scores": int((good[-2] != wc[-2]).sum()),
        },
    )


@torch.no_grad()
def evaluate(models, d, log, t, comp, p, known):
    data = create(d, log, t, p)
    pred = {}
    for k, net in models.items():
        pred[k] = net.read(data, "late" if k == "late" else "inside")[0]
    net = models["native"]
    bad, good, revision = change_trace(net, d, log, t, p)
    assert torch.equal(good, pred["native"])
    for k in (
        "removed_memory",
        "reverse",
        "removed_write",
        "no_score",
        "mean_write",
        "expanded",
    ):
        pred[k] = net.read(data, k)[0]
    expansion = float((pred["expanded"] - good).abs().max())
    assert expansion < 1e-9 and torch.equal(pred["expanded"] > 0.5, good > 0.5)
    pred["direct"], w, err = m.verify(d, p, log, comp)
    pred.update(m.controls(d, p, w, log, comp))
    pred["known"] = m.direct(d, known, m.belief(d, log, known.law))
    before = {"native": bad.reshape(-1, 2)}
    rows = s.grade(
        {k: v.view(-1, 2) for k, v in pred.items()},
        before,
        t.y.view(-1, 2),
        max(err, expansion),
    )

    def by(mask):
        return {
            "n": int(mask.sum()),
            "hits": {
                k: int(((prob[mask] > 0.5) == t.y[mask].bool()).sum())
                for k, prob in pred.items()
            },
        }

    return {
        **rows,
        "by_relation": {str(int(v)): by(t.c == v) for v in C},
        "cost": {
            "checks": int((log.actions >= 0).sum()),
            "verified": int((log.actions == 4).sum()),
            **revision,
        },
    }


def wiring(seed, strength):
    axis, base, p = prepare(seed, strength)
    first = Reader().double()
    trainlaw = m.Law(strength=strength)
    source, rec, truth, _ = episode(seed + 3000, 96 * 128, axis, p, trainlaw)
    rel = create(source, rec, truth, p)
    models = {}
    costs = {}
    for name in TRAIN:
        models[name], costs[name] = fit(first, base, rel, name)
    with torch.no_grad():
        ordinary = q.plain(seed + 4000, 1024, axis)
        pred = {k: v.plain(ordinary.x, ordinary.mean) for k, v in models.items()}
        rows = {"plain": s.grade(pred, {}, ordinary.y, 0.0)}
        for j, (label, law) in enumerate(m.LAWS.items()):
            law = law._replace(strength=strength)
            args = episode(seed + 20000 + 1000 * j, 1024, axis, p, law)
            rows[label] = evaluate(models, *args, p, m.Params(axis, law))
    return {
        "seed": seed,
        "rows": rows,
        "costs": costs,
        "params": p.law._asdict(),
        "train_checks": int((rec.actions >= 0).sum()),
    }


def study(seeds=SEEDS, strength=0.8):
    wires = [wiring(seed, strength) for seed in seeds]
    test = {}
    for name in ("plain", *m.LAWS):
        rows = [w["rows"][name] for w in wires]
        z = s.summary(rows)
        if name != "plain":
            for k in ("by_relation", "cost"):
                z[k] = b.total([r[k] for r in rows])
        test[name] = z
    plain = test["plain"]
    keep = (
        plain["arms"]["adapter"]["correct"] - plain["arms"]["native"]["correct"]
        <= 0.005 * plain["n"]
    )
    wins = {
        k: all(s.robust(test[e], k) for e in m.LAWS)
        for k in test["usual"]["arms"]
        if k not in ("native", "known")
    }
    return {
        "wires": wires,
        "test": test,
        "preserved": keep,
        "beats": wins,
        "candidate": keep and all(wins.values()),
        "diagnostic": all(wins[k] for k in ("late", "mean_write", "removed_write")),
        "restored": True,
        "strength": strength,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
