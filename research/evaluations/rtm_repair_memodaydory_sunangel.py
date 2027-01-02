"""SUNANGEL. Signed exchange-equivariant states and unlabeled prior updates."""

import itertools
import json

import rtm_repair_memodaydory_sungem as g
import torch
from rtm_repair_memodaydory_sungem import C, D, m, q, s
from torch import nn
from torch.nn import functional as F

SEEDS = range(26501001, 26501009)
MODES = ("warm", "cold", "tune", "native")


def adapt(d, p, steps=12):
    # Neither the latent class nor the answer or the selector enters this likelihood.
    density, _ = m.components(d._replace(t=torch.zeros_like(d.t)), p)
    prior = m.probs(p.law)
    n = m.initial(p.law)[0].sum(-1)[(d.n > 0).sum(-1)] / prior
    like = n * density
    history = []
    for _ in range(steps):
        mass = like * prior
        history.append(float(mass.sum(1).log().mean()))
        prior = (mass / mass.sum(1, keepdim=True)).mean(0)
    history.append(float((like * prior).sum(1).log().mean()))
    assert min(b - a for a, b in itertools.pairwise(history)) >= -1e-10
    return m.Params(p.axis, p.law._replace(c=tuple(prior.tolist()))), history


class Exchange(nn.Module):
    def __init__(self, p, mode):
        super().__init__()
        start = mode in ("warm", "tune")
        a = 1.25
        b = a * p.law.strength if start else 0.0
        axis = (
            p.axis.clone()
            if mode != "native"
            else F.normalize(torch.randn(8, dtype=D), dim=0)
        )
        self.axis = nn.Parameter(axis, requires_grad=mode in ("tune", "native"))
        self.coeff = nn.Parameter(torch.tensor([a, b, -2 * a * b, -b * b], dtype=D))

    def project(self, x):
        return x @ F.normalize(self.axis, dim=0)

    def plain(self, x, r):
        logits = 2 * self.coeff[0] * self.project(x)
        return s.combine(logits.sigmoid().unsqueeze(-1), r).squeeze(-1)

    def logits(self, x, mode="inside"):
        a, b, d, f = self.coeff
        proj = self.project(x)
        if mode == "removed":
            b, d, f = 0 * b, 0 * d, 0 * f
        if mode == "expanded":
            u = proj @ q.SIGNS.T
            v = proj @ q.SIGNS.flip(1).T
            raw = a * u[:, None, :] + b * C[None, :, None] * v[:, None, :]
        else:
            h = a * proj[:, None, :] + b * C[None, :, None] * proj.flip(1)[:, None, :]
            raw = h @ q.SIGNS.T
        return raw + (d * C[:, None] * q.SIGNS.prod(1) + f * C[:, None].square())

    def predict(self, data, mode="inside"):
        w = data.memory
        if mode == "uniform":
            w = torch.ones_like(w) / 3
        if mode == "inverse":
            w = w[:, [1, 0, 2]]
        val = self.logits(data.x, mode) + w.log().unsqueeze(-1)
        mass = val.flatten(1).softmax(1).view_as(val)
        states = mass.sum(1) @ ((q.SIGNS + 1) / 2)
        out = s.combine(states[..., None], data.r).squeeze(-1)
        return out, mass


def fit(p, base, rel, mode):
    net = Exchange(p, mode)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    schedule = [1, 0, 1, 0, 0] * 32 if mode == "native" else [0] * 96
    normal = q.chunks(base)
    special = iter(g.Data(*u) for u in zip(*(a.split(256) for a in rel), strict=True))
    for plain in schedule:
        opt.zero_grad(set_to_none=True)
        if plain:
            d = next(normal)
            out = net.plain(d.x, d.mean)
        else:
            d = next(special)
            out = net.predict(d)[0]
        F.binary_cross_entropy(out, d.y).backward()
        opt.step()
    return net.eval()


def revision(net, d, log, t, p):
    def trace(raw):
        x = g.create(raw, log, t, p)
        pred, state = net.predict(x)
        return x.memory, state, pred, pred > 0.5

    corrupt = g.disturb(d)
    bad = trace(corrupt)
    clean = trace(d)
    current = corrupt
    for ref in (clean, bad, clean):
        current = g.disturb(current)
        assert all(torch.equal(a, b) for a, b in zip(ref, trace(current), strict=True))
    assert all(torch.equal(a[1::2], b[1::2]) for a, b in zip(clean, bad, strict=True))
    return bad[-2], clean[-2]


def agree(a, b):
    err = float((a - b).abs().max())
    assert err < 1e-9 and torch.equal(a > 0.5, b > 0.5)
    return err


def gains(a, z, target):
    left = ((a > 0.5) == target.bool()).reshape(-1, 2)
    right = ((z > 0.5) == target.bool()).reshape(-1, 2)
    return {
        "contrast": s.contrast(a.view(-1, 2), z.view(-1, 2), target.view(-1, 2)),
        "best": int((right.long().sum(1) - left.long().sum(1)).max()),
        "pair_best": int((right.all(1).long() - left.all(1).long()).max()),
    }


def evaluate(models, start, p, fresh, d, log, t, comp):
    data = g.create(d, log, t, fresh)
    base = g.create(d, log, t, p)
    pred = {k: net.predict(data)[0] for k, net in models.items()}
    net = models["warm"]
    for k in ("uniform", "inverse", "removed", "expanded"):
        pred[k] = net.predict(data, k)[0]
    pred["warm_old"] = net.predict(base)[0]
    pred["direct_old"], _, e = m.verify(d, p, log, comp)
    pred["direct"], _, e2 = m.verify(d, fresh, log, comp)
    bad, clean = revision(net, d, log, t, fresh)
    assert torch.equal(clean, pred["warm"])
    err = max(
        e,
        e2,
        agree(clean, pred["expanded"]),
        agree(start.predict(data)[0], pred["direct"]),
        agree(start.predict(base)[0], pred["direct_old"]),
    )
    for k, model in models.items():
        err = max(err, agree(model.predict(data, "expanded")[0], pred[k]))
    changed = {k: gains(pred[k + "_old"], pred[k], t.y) for k in ("direct", "warm")}
    rows = s.grade(
        {k: a.view(-1, 2) for k, a in pred.items()},
        {"warm": bad.view(-1, 2)},
        t.y.view(-1, 2),
        err,
        "warm",
    )
    return {**rows, "changes": changed}


def wiring(seed):
    axis, plain, p = g.prepare(seed, 1.6)
    d, rec, t, _ = g.episode(seed + 3000, 96 * 128, axis, p, m.Law(strength=1.6))
    train = g.create(d, rec, t, p)
    start = Exchange(p, "warm")
    models = {k: fit(p, plain, train, k) for k in MODES}
    rows = {}
    with torch.no_grad():
        base = q.plain(seed + 4000, 1024, axis)
        out = {k: v.plain(base.x, base.mean) for k, v in models.items()}
        out["start"] = start.plain(base.x, base.mean)
        rows["plain"] = s.grade(out, {}, base.y, 0.0, "warm")
        for j, (name, law) in enumerate(m.LAWS.items()):
            law = law._replace(strength=1.6)
            support, _, _ = m.trial(seed + 30000 + j * 1000, 1024, axis, law)
            fresh, history = adapt(support, p)
            episode = g.episode(seed + 20000 + j * 1000, 1024, axis, p, law)
            rows[name] = {
                **evaluate(models, start, p, fresh, *episode),
                "prior": fresh.law.c,
                "loglike": history,
            }
    return {
        "seed": seed,
        "fit": p.law._asdict(),
        "coeff": {k: v.coeff.detach().tolist() for k, v in models.items()},
        "rows": rows,
    }


def summarize(rows):
    result = s.summary(rows, "warm")
    changes = {}
    for arm in ("warm", "direct"):
        diffs = {}
        for metric, key in (("correct", "best"), ("pairs", "pair_best")):
            ds = [
                v["arms"][arm][metric] - v["arms"][arm + "_old"][metric] for v in rows
            ]
            diffs[metric] = {
                "delta": sum(ds),
                "leave_wire": sum(ds) - max(ds),
                "leave_pair": sum(ds) - max(v["changes"][arm][key] for v in rows),
            }
        changes[arm] = diffs
    good = all(
        v[key] > 0
        for a in changes.values()
        for v in a.values()
        for key in ("leave_wire", "leave_pair")
    )
    mean_prior = [sum(r["prior"][i] for r in rows) / len(rows) for i in range(3)]
    return {**result, "prior": mean_prior, "changes": changes, "better": good}


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {k: summarize([w["rows"][k] for w in wires]) for k in m.LAWS}
    plain = s.summary([w["rows"]["plain"] for w in wires], "warm")
    keep = (
        plain["arms"]["start"]["correct"] - plain["arms"]["warm"]["correct"]
        <= 0.005 * plain["n"]
    )
    wins = {
        k: all(s.robust(r, k) for r in test.values())
        for k in test["usual"]["arms"]
        if k != "warm"
    }
    return {
        "wires": wires,
        "plain": plain,
        "test": test,
        "preserved": keep,
        "beats": wins,
        "restored": True,
        "adapted": all(test[k]["better"] for k in ("erase", "reverse")),
        "candidate": keep and all(wins.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
