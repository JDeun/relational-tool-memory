"""SHRIKEBILL. Cross-command state writes under drifting report assignments."""

import copy
import json
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_spadebill as b
import rtm_repair_memodaydory_sungrebe as s
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = range(22102001, 22102009)
D = torch.float64
SIGNS = torch.tensor(list(product((-1.0, 1.0), repeat=2)), dtype=D)
TRAIN = ("adapter", "partial", "tune", "native", "generic", "late")


class Batch(NamedTuple):
    x: torch.Tensor
    mean: torch.Tensor
    features: torch.Tensor
    y: torch.Tensor


def inputs(seed, n, axis, alpha):
    rng = torch.Generator().manual_seed(seed)
    bits = 1 - 2 * (torch.rand(n, 2, 2, dtype=D, generator=rng) < 0.5).double()
    x = 1.25 * (bits + alpha * bits.flip(-1))[..., None] * axis + torch.randn(
        n, 2, 2, 8, dtype=D, generator=rng
    )
    return x, bits


def targets(bits, r):
    return (torch.where(r > 0, bits[..., 1], bits[..., 0]) > 0).double()


def plain(seed, n, axis):
    x, bits = inputs(seed, n, axis, 0.0)
    r = (
        1
        - 2
        * (
            torch.rand(
                n, 2, dtype=D, generator=torch.Generator().manual_seed(seed + 100)
            )
            < 0.5
        ).double()
    )
    return Batch(x, r, x.new_zeros(n, 2, 12), targets(bits, r))


def evidence(log, p):
    post = b.posterior(log, p)
    mean = 2 * post[:, 0].sum(1) - 1
    mean = torch.where(mean.abs() < 1e-12, 0.0, mean)
    take = F.one_hot(log.actions.clamp_min(0), 3) * (log.actions >= 0)[..., None]
    x, y = (u.prod(-1) for u in log.data)
    feat = torch.cat(
        (x, y, (take * log.responses.prod(-1)[..., None]).sum(1), take.sum(1)), 1
    )
    return mean.reshape(-1, 2), feat.reshape(-1, 2, 12)


def related(seed, n, axis, p, policy, law):
    obs, ask, t = b.world(seed, 2 * n, law)
    log = b.collect(obs, ask, policy)
    x, bits = inputs(seed + 20000, n, axis, 0.6)
    return Batch(x, *evidence(log, p), targets(bits, t.r.reshape(n, 2))), log


def change(log):
    z = log.responses.clone()
    z[::2, 0, 1] *= -1
    return log._replace(responses=z)


class Reader(s.Reader):
    def __init__(self):
        super().__init__()
        del self.memory
        self.k = nn.Parameter(torch.randn(16) * 0.25)
        self.v = nn.Parameter(torch.zeros(2, 16))
        self.temp = nn.Parameter(torch.zeros(()))
        self.net = nn.Sequential(
            nn.Linear(12, 8), nn.Tanh(), nn.Linear(8, 1), nn.Tanh()
        )

    def route(self, data, generic=False):
        if generic:
            return self.net(data.features).squeeze(-1)
        return (data.mean.atanh() * self.temp.exp()).tanh()

    def vector(self, r):
        return self.v[0] + r.abs()[..., None] * self.v[1]

    def read(self, x, r, mode="inside"):
        h = self.stem(x)
        if mode == "late":
            code = h
            score = self.head(h)
        else:
            gain = (h @ self.k).tanh().flip(-1)[..., None]
            v = self.vector(r)
            if mode == "expanded":
                code = (
                    self.head[0](h)
                    + F.linear(v, self.head[0].weight).unsqueeze(-2) * gain
                )
                score = self.head[2](code.tanh())
            else:
                assert mode == "inside"
                code = h + v.unsqueeze(-2) * gain
                score = self.head(code)
        return s.combine(score.sigmoid(), r).squeeze(-1), code


def chunks(d):
    return iter(Batch(*v) for v in zip(*(a.split(128) for a in d), strict=True))


def train(start, base, relation, name):
    model = copy.deepcopy(start)
    if name != "generic":
        del model.net
    else:
        del model.temp
    if name == "late":
        del model.k, model.v
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    plans = (
        [1] * 64 + [0] * 96
        if name in ("adapter", "partial", "tune")
        else [1, 0, 1, 0, 0] * 32
    )
    tasks = [chunks(relation), chunks(base)]
    total = 0
    fixed = {}
    for j, normal in enumerate(plans):
        if j == 64 and name in ("adapter", "partial"):
            model.stem.requires_grad_(False)
            if name == "adapter":
                model.head.requires_grad_(False)
            fixed = {
                k: v.detach().clone()
                for k, v in model.named_parameters()
                if not v.requires_grad
            }
        d = next(tasks[normal])
        opt.zero_grad(set_to_none=True)
        r = d.mean if normal else model.route(d, name == "generic")
        prob, _ = model.read(d.x, r, "late" if normal or name == "late" else "inside")
        F.binary_cross_entropy(prob, d.y).backward()
        total += sum(a.numel() for a in model.parameters() if a.grad is not None)
        opt.step()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in fixed.items())
    return model.eval(), {
        "all": sum(a.numel() for a in model.parameters()),
        "final_trainable": sum(
            a.numel() for a in model.parameters() if a.requires_grad
        ),
        "updates": total,
    }


def infer(base, relation):
    chosen = s.combine(base.x, base.mean)
    u = (chosen * (2 * base.y - 1)[..., None]).mean((0, 1))
    u = u / u.norm()
    a, c = (relation.x @ u).reshape(-1, 2).unbind(-1)
    alpha = ((a - a.mean()) * (c - c.mean())).mean() / (2 * 1.25**2)
    return u, float(alpha)


def direct(x, route, axis, alpha):
    centers = 1.25 * (SIGNS + alpha * SIGNS.flip(1))
    ll = -0.5 * ((x @ axis).unsqueeze(-2) - centers).square().sum(-1)
    marginal = ll.softmax(-1) @ ((SIGNS + 1) / 2)
    return s.combine(marginal[..., None], route).squeeze(-1)


def selective(net, x, r, expanded=False):
    """Certify binary choices before encoding the second command."""
    a = x.reshape(-1, 2, 8)
    t = r.flatten()
    rows = torch.arange(len(a))
    first = (t >= 0).long()
    w = (1 + t.abs()) / 2
    h = net.stem(a[rows, first])
    mid = net.head[0](h)
    v = net.vector(t)
    mapped = F.linear(v, net.head[0].weight)
    ends = (
        torch.stack((mid - mapped.abs(), mid + mapped.abs())).tanh()
        * net.head[2].weight
    )
    lo = (ends.amin(0).sum(1) + net.head[2].bias).sigmoid()
    hi = (ends.amax(0).sum(1) + net.head[2].bias).sigmoid()
    decision = w * lo > 0.5 + 1e-10
    live = ~(decision | (w * hi + 1 - w < 0.5 - 1e-10))
    j = rows[live]
    if len(j):
        other = net.stem(a[j, 1 - first[j]])
        pair = torch.stack((h[j], other), 1)
        gain = (pair @ net.k).tanh().flip(-1)[..., None]
        if expanded:
            z = torch.stack((mid[j], net.head[0](other)), 1) + mapped[j, None, :] * gain
            scores = net.head[2](z.tanh()).sigmoid()
        else:
            scores = net.head(pair + v[j, None, :] * gain).sigmoid()
        decision[j] = s.combine(scores, -t[j].abs()).flatten() > 0.5
    return tuple(z.reshape_as(r) for z in (first, live, decision))


def trace(models, data, log, p):
    d = data._replace(**dict(zip(("mean", "features"), evidence(log, p), strict=True)))
    scores = {}
    state = [d.mean, d.features]
    for name, model in models.items():
        g = model.route(d, name == "generic")
        scores[name], code = model.read(d.x, g, "late" if name == "late" else "inside")
        state.extend([g, code, scores[name], scores[name] > 0.5])
    net = models["native"]
    route = net.route(d)
    for key, g, mode in (
        ("removed_cross", route, "late"),
        ("removed_memory", 0 * route, "inside"),
        ("reverse", -route, "inside"),
        ("expanded", route, "expanded"),
    ):
        scores[key] = net.read(d.x, g, mode)[0]
    error = float((scores["expanded"] - scores["native"]).abs().max())
    one = selective(net, d.x, route)
    two = selective(net, d.x, route, True)
    assert error < 1e-9 and torch.equal(
        scores["expanded"] > 0.5, scores["native"] > 0.5
    )
    assert all(torch.equal(l, r) for l, r in zip(one, two, strict=True))
    assert torch.equal(one[-1], scores["native"] > 0.5)
    state.extend(one)
    return scores, state, error


def evaluate(models, data, log, p, axis, law, est):
    a = change(log)
    c = change(a)
    w = change(c)
    rep = change(w)
    before, bad, e0 = trace(models, data, a, p)
    scores, clean, e1 = trace(models, data, log, p)
    for alternate, reference in ((c, clean), (w, bad), (rep, clean)):
        _, check, _ = trace(models, data, alternate, p)
        assert all(torch.equal(l, r) for l, r in zip(check, reference, strict=True))
    assert all(torch.equal(l[:, 1], r[:, 1]) for l, r in zip(clean, bad, strict=True))
    scores["direct"] = direct(data.x, data.mean, *est)
    scores["calibrated"] = direct(data.x, models["native"].route(data), *est)
    matched = evidence(log, b.parameters(law))[0]
    scores["known"] = direct(data.x, matched, axis, 0.6)
    stats = s.grade(scores, before, data.y, max(e0, e1))
    first, live, decision = clean[-3:]
    stats["work"] = {
        "checks": int((log.actions >= 0).sum()),
        "first_right": int(first.sum()),
        "skip": int((~live).sum()),
        "encoded": int(live.numel() + live.sum()),
        "corrupt_skip": int((~bad[-2]).sum()),
        "priority_changed": int((first != bad[-3]).sum()),
        "exit_changed": int((live != bad[-2]).sum()),
        "answer_changed": int((decision != bad[-1]).sum()),
    }
    return stats


def wiring(seed):
    # Run IDs are not raw generator seeds. Separate all streams from SPADEBILL.
    offset = seed + 500000
    torch.manual_seed(offset)
    axis = s.unit(offset)
    start = Reader().double()
    p = b.fit(b.world(offset + 1000, 4096, b.Law(), True))
    policy = b.tree(p)
    base = plain(offset + 2000, 64 * 128, axis)
    relation, receipts = related(offset + 3000, 96 * 128, axis, p, policy, b.Law())
    est = infer(base, relation)
    models = {}
    costs = {}
    for k in TRAIN:
        models[k], costs[k] = train(start, base, relation, k)
    rows = {}
    with torch.no_grad():
        ordinary = plain(offset + 4000, 1024, axis)
        pred = {
            k: m.read(ordinary.x, ordinary.mean, "late")[0] for k, m in models.items()
        }
        pred["direct"] = direct(ordinary.x, ordinary.mean, est[0], 0.0)
        rows["plain"] = s.grade(pred, {}, ordinary.y, 0.0)
        for j, (name, law) in enumerate(b.LAWS.items()):
            data, log = related(offset + 40000 + 1000 * j, 1024, axis, p, policy, law)
            rows[name] = evaluate(models, data, log, p, axis, law, est)
    return {
        "seed": seed,
        "fit": p._asdict(),
        "alpha": est[1],
        "cosine": float(axis @ est[0]),
        "train_checks": int((receipts.actions >= 0).sum()),
        "rows": rows,
        "costs": costs,
    }


def study():
    wires = [wiring(seed) for seed in SEEDS]
    summary = {}
    for name in ["plain", *b.LAWS]:
        rows = [w["rows"][name] for w in wires]
        summary[name] = s.summary(rows)
        if name != "plain":
            summary[name]["work"] = b.total([r["work"] for r in rows])
    baseline = summary["plain"]
    keep = (
        baseline["arms"]["adapter"]["correct"] - baseline["arms"]["native"]["correct"]
        <= 0.005 * baseline["n"]
    )
    gates = {
        k: all(s.robust(summary[env], k) for env in b.LAWS)
        for k in summary["usual"]["arms"]
        if k not in ("native", "known")
    }
    diagnostic = gates["late"] and gates["removed_cross"]
    return {
        "wires": wires,
        "test": summary,
        "preserved": keep,
        "beats": gates,
        "diagnostic": diagnostic,
        "restored": True,
        "candidate": keep and all(v for k, v in gates.items() if k != "expanded"),
        "passes": keep and all(gates.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
