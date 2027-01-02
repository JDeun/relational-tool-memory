"""Carry a clean and a doubtful archive through separate recurrent updates."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudgateibis as b
import torch
from rtm_repair_memodaydory_fernshoalwren import a, acquire, agree, base, rank, targets
from rtm_repair_memodaydory_maplehilltern import Filter
from rtm_repair_memodaydory_rainbirchtern import marginal, mix

SEEDS = range(344701001, 344701009)
GRID = (1, 0, 0.5, 2, 4, -1, -4)


def split(archives, coef):
    res = []
    for ar in archives:
        f = Filter(ar, coef, "memory", False, False)
        q = f.w[1:].sum()
        assert f.w[0] > 0 and q > 0
        yes = marginal(f.b[0])
        no = marginal(mix(f.w[1:] / q, f.b[1:]))
        assert abs(yes - a.initial(ar, coef, True)).max() < 1e-10
        assert abs(f.w[0] * yes + q * no - a.initial(ar, coef, False)).max() < 1e-10
        res.append((yes, no, np.log(f.w[0]) - np.log(q)))
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*res, strict=True))


def explicit(data, core):
    # Direct reference. Sum out the wiring and cause axes independently per mode.
    p, e, _, obs, masks, tabs, _, baseline, _ = data
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    prior = p.new_tensor(base.MASS)[None, :, None, None, None]
    x = prior * p[:, None]
    result = []
    for t in range(20):
        y = x * obs[:, t, None]
        z = y.sum((1, 2, 3, 4))
        simple = (x * baseline[:, t, None]).sum((1, 2, 3, 4))
        post = y / z[:, None, None, None, None]
        ans = base.answers(post.sum(1), masks[:, t], tabs[:, t])
        result.append((ans, z, simple))
        now = post.sum((2, 3, 4))
        prev = x.sum((2, 3, 4))
        info = torch.stack(
            [
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ],
            1,
        )
        rate = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        u = post * (1 - rate) + post.sum(1, keepdim=True) * prior * rate
        v = 0.9 * u + 0.05 * (u[:, :, :, base.GROUP[1]] + u[:, :, :, base.GROUP[2]])
        f = base.switches(p, scale, lag, e[:, t + 2 : t + 5, 40].flip(-1))[
            ..., None, None
        ]
        w = (1 - f) * v + f * v.flip(-1)
        right = w.sum(1, keepdim=True)
        x = w.sum(3, keepdim=True) * (
            right / right.sum(3, keepdim=True).clamp_min(1e-100)
        )
    return tuple(torch.stack(xs, 1) for xs in zip(*result, strict=True))


def component(data, core, kind, p):
    visible = [p, *data[1:]]
    if kind == "reference":
        return (*explicit(visible, core), [])
    trace = []
    rows = []

    def observe(f, score, alpha, effect, state, obs, baseline, **kwargs):
        rows.append(
            torch.stack(
                [(state * r[:, None]).sum((1, 2, 3, 4)) for r in (obs, baseline)], 1
            )
        )
        return f

    y = b.forward(visible, core, kind, 0, op=observe, track=trace)
    z = torch.stack(rows, 1)
    assert z.min() > 0
    return y, z[..., 0], z[..., 1], [it[0] for it in trace]


def branches(data, core, kind, prior):
    pa, pb, odds = prior
    y, u, v, t = component(data, core, kind, pa)
    z, r, s, h = component(data, core, kind, pb)
    ordinary = v.log() - s.log()
    live = u.log() - r.log() - ordinary
    return y, z, odds[:, None], ordinary, live, (t, h)


def predict(parts, beta, policy="carry"):
    yes, no, start, regular, live, _ = parts
    fresh = regular + beta * live
    updated = start + fresh.cumsum(1)
    if policy == "fixed":
        updated = start.expand_as(regular)
    if policy == "local":
        updated = start + fresh
    if policy == "temporary":
        updated = start + regular.cumsum(1) + beta * live
    wt = updated.sigmoid()
    if policy == "reverse":
        wt = 1 - wt
    return wt[..., None] * yes + (1 - wt[..., None]) * no, wt


def check_product(parts):
    _, _, start, x, y, _ = parts
    ref = start[:, 0].sigmoid()
    other = (-start[:, 0]).sigmoid()
    steps = []
    for j in range(x.shape[1]):
        a1 = ref * (x[:, j] + y[:, j]).exp()
        ref, other = a1 / (a1 + other), other / (a1 + other)
        steps.append(ref)
    err = (predict(parts, 1)[1] - torch.stack(steps, 1)).abs().max().item()
    assert err < 1e-10
    return err


def choose(first, n, coef, models):
    data, sealed, ctx = acquire(first, coef, models, n)
    start = split([ar for _, _, ar in ctx], coef)
    preds = {}
    for k in b.KINDS:
        paths = branches(data, models["adjust"], k, start)
        preds[k] = torch.stack([predict(paths, g)[0] for g in GRID])
    gold = targets(sealed, preds["flat"][0])
    target = torch.eye(4, dtype=data[0].dtype)[gold]
    fit = {}
    for key, p in preds.items():
        losses = (p - target).square().sum(-1).mean((1, 2)).tolist()
        fit[key] = (
            next(
                g for g, l in zip(GRID, losses, strict=True) if l <= min(losses) + 1e-12
            ),
            losses,
        )
    return fit, sum(t >= 0 for t, _, _ in ctx)


def diagnostic(data, coef, core, ctx, beta):
    def replay(corrected):
        archives = []
        for _, flips, ar in ctx:
            if corrected:
                ar = [
                    (q, y ^ int(f), c) for (q, y, c), f in zip(ar, flips, strict=True)
                ]
            archives.append(ar)
        parts = branches(data, core, "flat", split(archives, coef))
        y, trust = predict(parts, beta)
        return parts, y, trust, b.fingerprint([trust, y, parts[0]])

    orig = replay(False)
    corrected = replay(True)
    for flag, ref in ((False, orig), (True, corrected)):
        repeated = replay(flag)
        assert ref[0][-1] == repeated[0][-1] and ref[-1] == repeated[-1]
        assert torch.equal(ref[1], repeated[1]) and torch.equal(ref[2], repeated[2])
    return orig, corrected


def study(seeds):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    chosen, count = choose(first + 80000, n, coef, models)
    beta = chosen["flat"][0]
    data, sealed, ctx = acquire(first, coef, models, n)
    start = split([ar for _, _, ar in ctx], coef)
    old, new = diagnostic(data, coef, core, ctx, beta)
    parts, y, trust, signature = old
    pred = {
        "memory": y,
        "trust_only": parts[0],
        "repair_only": new[1],
        "fixed": new[0][0],
    }
    direct = branches(data, core, "reference", start)
    errors = [check_product(parts), agree(y, predict(direct, beta)[0])]
    for j in (0, 1):
        errors.append(agree(parts[j], direct[j]))
    for j in (3, 4):
        errors.append((parts[j] - direct[j]).abs().max().item())
    for policy in ("fixed", "reverse", "local", "temporary"):
        pred["trust_" + policy] = predict(parts, beta, policy)[0]
    pred["no_live"] = predict(parts, 0)[0]
    pred["opposite"] = predict(parts, -beta)[0]
    pred["bayes"] = predict(parts, 1)[0]
    for kind in b.KINDS:
        pred[kind + "_off"] = b.forward(data, core, kind, 0)
        if kind == "flat":
            continue
        other = branches(data, core, kind, start)
        errors.append(check_product(other))
        pred[kind + "_same"] = predict(other, beta)[0]
        pred[kind + "_fit"] = predict(other, chosen[kind][0])[0]
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    for tag in ("adjust", "calibrated"):
        pred[tag] = a.r.forward(
            data, models[tag], torch.zeros(80, dtype=y.dtype), "memory", 1.0
        )
    errors.append(agree(pred["full_off"], pred["adjust"]))
    active = (data[3] != data[7]).flatten(2).any(2)
    assert active.sum(1).max() <= 1
    pre = active.cumsum(1) == 0
    later = (active.cumsum(1) - active.long()) == 0
    if pre.any():
        errors.append(agree(y[pre], pred["no_live"][pre]))
    errors.append(agree(y[later], pred["trust_temporary"][later]))
    assert max(errors) < 1e-10
    for values in pred.values():
        rank(values)
    gold = targets(sealed, y)
    return {
        "training": chosen,
        "checks": count,
        "errors": errors,
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "gold": gold.tolist(),
        "prior": parts[2][:, 0].sigmoid().tolist(),
        "trust": trust.tolist(),
        "regular": parts[3].tolist(),
        "live": parts[4].tolist(),
        "restored": [signature, new[-1], parts[-1], new[0][-1]],
        "histories": [[at, any(flips)] for at, flips, _ in ctx],
        "damage": [sum(flips) for _, flips, _ in ctx],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
