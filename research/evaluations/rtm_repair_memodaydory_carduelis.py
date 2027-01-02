"""CARDUELIS. Discover a previously missing relation by allocating control trials."""

import json

import rtm_repair_memodaydory_whitestart as w
import torch
from rtm_repair_memodaydory_hawfinch import q
from rtm_repair_memodaydory_whitestart import h, m, s
from torch.nn.functional import normalize

SEEDS = range(30901001, 30901009)
CASES = {
    "usual": ("usual", 1.0),
    "rare": ("low_reverse", 1.0),
    "absent": ("absent", 1.0),
    "half": ("absent", 0.5),
    "ignored": ("absent", 0.0),
}


def slice_batch(batch, index):
    return w.Sample(
        m.Input(*(v[index] for v in batch.data)), *(z[index] for z in batch[1:])
    )


def force(seed, config, n, index, success):
    # The simulator performs a randomized mixture of compliance and the natural law.
    old = config.world.law
    p = tuple(
        (1 - success) * v + success * int(i == index) for i, v in enumerate(old.c)
    )
    new = config.world._replace(law=old._replace(c=p))
    return w.calibration(seed, config._replace(world=new), n)


def base_fit(batch, anchor):
    return w.recover(w.moments(batch, batch.link, w.BASE.rho), anchor)


def update(base, batch, index, kind="trust"):
    signed = batch.j if index == 0 else -batch.j
    if kind == "trust" and signed.mean() < 0.25:
        return base, False
    left, right = batch.data.x.unbind(1)
    first = h.sym(left * batch.data.o[:, None], right)
    if kind == "assume":
        effect = first if index == 0 else -first
    else:
        both = h.sym(left * (batch.data.o * batch.j / base.law.rho)[:, None], right)
        effect = (both + first if index == 0 else both - first) / 2
    u = normalize(base.vec[0], dim=0)
    direction = normalize(h.side_vectors(u, effect[None])[0], dim=0)
    vec = base.vec.clone()
    vec[1 + index] = direction * base.vec[1 + index].norm()
    return base._replace(vec=vec), True


def states(data, model, mode="inside"):
    prec = torch.linalg.inv(model.cov)
    u, v, z = model.vec
    side = torch.stack((v, -z, 0 * z))
    if mode == "removed":
        side = side * 0
    sign = -data.o if mode == "inverse" else data.o
    own = (data.x @ (prec @ u))[:, None]
    cross = (data.x.flip(1) @ (prec @ side.T)).transpose(1, 2)
    code = own + sign[:, None, None] * cross
    penalty = 2 * sign[:, None] * (side @ prec @ u)
    ll = (
        code @ q.SIGNS.T
        - ((side @ prec) * side).sum(1)[:, None]
        - penalty[..., None] * q.SIGNS.prod(1)
    )
    return code, ll


def adapt(data, model):
    ll = states(data, model)[1]
    den = ll.logsumexp(-1).softmax(-1)
    prior = m.probs(model.law)
    for _ in range(12):
        mass = den * prior
        prior = (mass / mass.sum(1, keepdim=True)).mean(0)
    return model._replace(law=model.law._replace(c=tuple(prior.tolist())))


def read(data, model, kind="inside"):
    code, ll = states(data, model, kind)
    weights, r = h.inputs(data, model.law)
    if kind == "uniform":
        weights = torch.ones_like(weights) / 3
    joint = ll + weights.log()[..., None]
    posterior = joint.flatten(1).softmax(-1).view_as(joint)
    if kind == "late":
        posterior = weights[..., None] * ll.softmax(-1)
    pred = posterior.sum(1) @ ((q.SIGNS + 1) / 2)
    prob = s.combine(pred[..., None], r).squeeze(-1)
    return code, posterior, prob, prob > 0.5


def revision(base, batch, support, d):
    def run(record):
        mod, used = update(base, record, 1)
        fresh = adapt(support, mod)
        return (fresh.vec, m.probs(fresh.law), *read(d, fresh)), used

    current = batch
    good, used = run(current)
    bad, swapped = run(batch._replace(j=-batch.j))
    for ref in (bad, good, bad, good):
        current = current._replace(j=-current.j)
        observed, _ = run(current)
        assert all(torch.equal(x, y) for x, y in zip(ref, observed, strict=True))
        assert torch.equal(base.vec[:2], observed[0][:2])
    assert all(torch.equal(v, t) for v, t in zip(current.data, batch.data, strict=True))
    assert torch.equal(current.j, batch.j)
    changes = {
        k: int((x != y).flatten(1).any(1).sum()) if x.ndim >= 2 else int((x != y).sum())
        for k, x, y in zip(
            ("slots", "prior", "state", "mass", "score", "answer"),
            good,
            bad,
            strict=True,
        )
    }
    changes.update({"active": int(used), "wrong_active": int(swapped)})
    return good[-2], bad[-2], changes


def evaluate(seed, kind, compliance):
    config = w.design(seed, kind)
    x, labels = h.anchors(seed + 100, 8, config.world, config.a)
    anchor = (x * labels[..., None]).mean((0, 1))
    bank = w.calibration(seed + 1000, config)
    start = base_fit(slice_batch(bank, slice(0, 7168)), anchor)
    minus = force(seed + 2000, config, 1024, 1, compliance)
    plus = force(seed + 3000, config, 512, 0, compliance)
    partial, _ = update(start, plus, 0)
    split, _ = update(partial, slice_batch(minus, slice(0, 512)), 1)
    models = {"natural": base_fit(bank, anchor), "base": start, "split": split}
    for name in ("trust", "always", "assume"):
        models[name] = update(start, minus, 1, name)[0]
    support = w.target(seed + 4000, config, kind)[0]
    d, t, (plain, bits), true = w.target(seed + 5000, config, kind)
    aligned = {}
    stale = {}
    estimated = {}
    outputs = {}
    simple = {}
    err = 0.0
    for name, model in models.items():
        fresh = adapt(support, model)
        estimated[name] = fresh
        stale[name] = read(d, model)[2]
        aligned[name] = float(
            normalize(model.vec[2], dim=0) @ normalize(true.vec[2], dim=0)
        )
        primary = read(d, fresh)[2]
        direct, simple[name], raw, e = w.report(fresh, d, plain)
        err = max(err, e, h.verify(primary, raw), h.verify(primary, direct))
        outputs[name] = primary
        outputs[name + "_old"] = stale[name]
    net = estimated["trust"]
    for key in ("uniform", "inverse", "removed", "late"):
        outputs[key] = read(d, net, key)[2]
    outputs["expanded"], _, outputs["raw"], _ = w.report(net, d, plain)
    good, bad, changed = revision(start, minus, support, d)
    assert torch.equal(good, outputs["trust"])
    tool = s.grade(
        {k: v.view(-1, 2) for k, v in outputs.items()},
        {"trust": bad.view(-1, 2)},
        t.y.view(-1, 2),
        err,
        "trust",
    )
    general = s.grade(simple, {}, (bits + 1) / 2, 0.0, "trust")
    return {
        "tool": tool,
        "general": general,
        "trace": changed,
        "align": aligned,
        "old": start.law.c,
        "fresh": net.law.c,
    }


def wiring(seed):
    return {
        "seed": seed,
        "rows": {
            k: evaluate(seed + 10000 * i, *v) for i, (k, v) in enumerate(CASES.items())
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {}
    for k in CASES:
        rows = [r["rows"][k] for r in wires]
        res = {
            name: s.summary([r[name] for r in rows], "trust")
            for name in ("tool", "general")
        }
        res["trace"] = m.b.total([r["trace"] for r in rows])
        res["align"] = {
            name: sum(r["align"][name] for r in rows) / len(rows)
            for name in rows[0]["align"]
        }
        test[k] = res
    gains = {
        k: all(s.robust(test[k]["tool"], ref) for ref in ("natural", "base"))
        for k in ("absent", "rare")
    }
    kept = all(
        test[k][j]["arms"]["natural"]["single"]["delta"] >= -0.005 * test[k][j]["n"]
        for k in ("usual", "ignored")
        for j in ("tool", "general")
    )
    passed = all(gains.values()) and kept
    return {
        "wires": wires,
        "test": test,
        "gains": gains,
        "kept": kept,
        "passed": passed,
        "restored": True,
        "candidate": passed and all(s.robust(v["tool"], "raw") for v in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
