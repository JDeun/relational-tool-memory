"""WEAVERBIRD. Trust the change relative to the observed untreated group."""

import json

import rtm_repair_memodaydory_carduelis as f
import torch
from rtm_repair_memodaydory_carduelis import h, m, q, s, w
from rtm_repair_memodaydory_whitestart import D
from torch import nn
from torch.nn import functional as F

SEEDS = range(31101001, 31101009)
CASES = {**f.CASES, "quarter": ("absent", 0.25)}
NAMES = ("adapter", "joint", "tune", "generic", "late")
COMPARE = NAMES[:2]


def trust(base, plain, forced):
    diff = float(plain.j.mean() - forced.j.mean())
    return (f.update(base, forced, 1, "always")[0] if diff >= 0.125 else base), diff


def reverse(batch):
    return batch._replace(j=-batch.j)


def revision(base, plain, forced, support, d):
    def run(log):
        mod, diff = trust(base, plain, log)
        fresh = f.adapt(support, mod)
        return diff, (log.j, fresh.vec, m.probs(fresh.law), *f.read(d, fresh))

    diff, good = run(forced)
    _, bad = run(reverse(forced))
    current = reverse(forced)
    for ref in (good, bad, good):
        current = reverse(current)
        _, observed = run(current)
        assert all(torch.equal(a, b) for a, b in zip(ref, observed, strict=True))
        assert torch.equal(base.vec[:2], observed[1][:2])
    return diff, good[-2], bad[-2], int((good[-1] != bad[-1]).sum())


class Ensemble(nn.Module):
    def __init__(self, model):
        super().__init__()
        start = model.vec.repeat(len(NAMES), 1, 1)
        start[1] = F.normalize(torch.randn(3, 8, dtype=D), dim=1)
        self.directions = nn.Parameter(start)
        self.register_buffer("fixed", start[0, 0].clone())
        self.register_buffer("prec", torch.linalg.inv(model.cov))
        self.generic = nn.Sequential(
            nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 3)
        ).double()

    def axes(self):
        frozen = torch.cat((self.fixed[None], self.directions[0, 1:]), 0)
        return torch.cat((frozen[None], self.directions[1:]), 0)

    def general(self, x):
        return (2 * (x @ self.prec) @ self.axes()[:, 0].T).sigmoid()

    def forward(self, d, law):
        weights, r = h.inputs(d, law)
        generic = self.generic(torch.cat((d.n, weights), 1)).softmax(-1)
        all_w = torch.stack((weights, weights, weights, generic, weights))
        axes = self.axes()
        u = axes[:, 0]
        side = axes[:, [1, 2, 2]] * h.C[None, :, None]
        flat = (d.x @ self.prec).flatten(0, 1)
        own = (flat @ u.T).T.reshape(len(NAMES), len(r), 1, 2)
        extra = (
            (flat @ side.flatten(0, 1).T)
            .T.reshape(len(NAMES), 3, len(r), 2)
            .transpose(1, 2)
            .flip(-1)
        )
        states = own + extra * d.o[None, :, None, None]
        cross = 2 * ((side @ self.prec) * u[:, None]).sum(2)
        offset = ((side @ self.prec) * side).sum(2)
        ll = (
            states @ q.SIGNS.T
            - offset[:, None, :, None]
            - (d.o[None, :, None] * cross[:, None])[..., None] * q.SIGNS.prod(1)
        )
        joint = ll[:-1] + all_w[:-1].log()[..., None]
        post = joint.flatten(2).softmax(-1).view_as(joint)
        late = weights[..., None] * ll[-1].softmax(-1)
        batch = torch.cat((post, late[None]), 0)
        prob = batch.sum(2) @ ((q.SIGNS + 1) / 2)
        return s.combine(prob[..., None], r[None]).squeeze(-1)


def train(seed, model, config):
    torch.manual_seed(seed)
    net = Ensemble(model)
    d, _, _, _, t = h.draw(seed + 100, 12288, config.world, config.a, config.b)
    x, y = h.anchors(seed + 200, 4096, config.world, config.a)
    x = x.reshape(-1, 8)
    y = (y.flatten() + 1) / 2
    opt = torch.optim.Adam(net.parameters(), lr=0.015)
    for i in range(96):
        idx = slice(i * 128, (i + 1) * 128)
        part = m.Input(*(v[idx] for v in d))
        sl = slice(i * len(x) // 96, (i + 1) * len(x) // 96)
        opt.zero_grad(set_to_none=True)
        g = net.general(x[sl])
        a = net(part, model.law)
        loss = F.binary_cross_entropy(
            a, t.y[idx].expand_as(a)
        ) + F.binary_cross_entropy(g, y[sl, None].expand_as(g))
        loss.backward()
        opt.step()
    assert torch.equal(net.axes()[0, 0], model.vec[0])
    return net.eval()


@torch.no_grad()
def evaluate_models(net, model, d, t, normal):
    x, bits = normal
    g = net.general(x.flatten(0, 1)).reshape(len(x), 2, -1)
    plain = {name: g[:, :, i] for i, name in enumerate(NAMES)}
    plain["start"] = (2 * x @ (net.prec @ model.vec[0])).sigmoid()
    output = dict(zip(NAMES, net(d, model.law), strict=True))
    output["start"] = f.read(d, model)[2]
    out = {}
    weights, r = h.inputs(d, model.law)
    for i, key in enumerate(COMPARE):
        local = model._replace(vec=net.axes()[i])
        pred = output.copy()
        for k in ("removed", "inverse", "uniform", "late_control"):
            pred[k] = f.read(d, local, "late" if k == "late_control" else k)[2]
        pred["direct"] = h.raw(d, weights, r, local.vec, net.prec)
        err = h.verify(pred[key], pred["direct"])
        out[key] = {
            "tool": s.grade(
                {k: v.view(-1, 2) for k, v in pred.items()},
                {},
                t.y.view(-1, 2),
                err,
                key,
            ),
            "general": s.grade(plain, {}, (bits + 1) / 2, 0.0, key),
        }
    return out


def run(seed, kind, success):
    config = w.design(seed, kind)
    x, y = h.anchors(seed + 100, 8, config.world, config.a)
    anchor = (x * y[..., None]).mean((0, 1))
    bank = w.calibration(seed + 1000, config)
    earlier = f.slice_batch(bank, slice(0, 7168))
    base = f.base_fit(earlier, anchor)
    probe = f.force(seed + 2000, config, 1024, 1, success)
    candidate, diff = trust(base, earlier, probe)
    nets = {
        "contrast": candidate,
        "natural": f.base_fit(bank, anchor),
        "ignore": base,
        "always": f.update(base, probe, 1, "always")[0],
        "fixed": f.update(base, probe, 1)[0],
    }
    net = train(seed + 3000, candidate, config)
    support = w.target(seed + 4000, config, kind)[0]
    d, t, normal, _ = w.target(seed + 5000, config, kind)
    preds = {}
    err = 0.0
    for k, mod in nets.items():
        new = f.adapt(support, mod)
        preds[k], _, raw, e = w.report(new, d, normal[0])
        err = max(err, h.verify(preds[k], raw), e)
    fresh = f.adapt(support, candidate)
    trained = evaluate_models(net, fresh, d, t, normal)
    check, clean, bad, changes = revision(base, earlier, probe, support, d)
    assert check == diff
    err = max(err, h.verify(clean, preds["contrast"]))
    grades = s.grade(
        {k: v.view(-1, 2) for k, v in preds.items()},
        {"contrast": bad.view(-1, 2)},
        t.y.view(-1, 2),
        err,
        "contrast",
    )
    return {
        **grades,
        "models": trained,
        "diff": diff,
        "changes": changes,
        "active": int(diff >= 0.125),
    }


def wiring(seed):
    return {
        "seed": seed,
        "rows": {
            k: run(seed + 10000 * i, *spec) for i, (k, spec) in enumerate(CASES.items())
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in CASES:
        rows = [z["rows"][k] for z in wires]
        test[k] = {
            **s.summary(rows, "contrast"),
            "models": {
                name: {
                    task: s.summary([v["models"][name][task] for v in rows], name)
                    for task in ("tool", "general")
                }
                for name in COMPARE
            },
            "changes": sum(r["changes"] for r in rows),
            "active": sum(r["active"] for r in rows),
        }
    gain = all(s.robust(test[k], "fixed") for k in ("half", "quarter"))
    keep = all(
        test[k]["arms"]["natural"]["single"]["delta"] >= -0.005 * test[k]["n"]
        for k in ("usual", "rare")
    )
    training = {}
    for name in COMPARE:
        results = [z["models"][name] for z in test.values()]
        plain = all(
            r["general"]["arms"]["start"]["single"]["delta"]
            >= -0.005 * r["general"]["n"]
            for r in results
        )
        wins = {
            k: all(s.robust(r["tool"], k) for r in results)
            for k in results[0]["tool"]["arms"]
            if k != name
        }
        training[name] = {
            "general": plain,
            "beats": wins,
            "candidate": plain and all(wins.values()),
        }
    return {
        "wires": wires,
        "test": test,
        "restored": True,
        "training": training,
        "gain": gain,
        "keep": keep,
        "passed": keep and gain and not test["ignored"]["active"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
