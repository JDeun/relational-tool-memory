"""Collapse two live posterior branches after a single verified observation."""

import json

import rtm_repair_memodaydory_birchbaydove as schedule
import torch
from rtm_repair_memodaydory_maplebrooktern import base, mix, norm, state
from rtm_repair_memodaydory_stonehilltern import (
    a,
    acquire,
    agree,
    archive,
    b,
    blocks,
    error,
    first_best,
    learned,
    rank,
    targets,
)

SEEDS = range(360101001, 360101009)


class One(schedule.Policy):
    arms = ("memory",)

    def choices(self, *args):
        return {"memory": super().choices(*args)["memory"]}


def sample(first, n, coef, core):
    policy = One()
    groups, sealed, records, choices, flags = acquire(first, n, coef, core, {}, policy)
    calls = choices["memory"]
    m = len(calls)
    paths = [policy.log[i::m] for i in range(m)]
    assert m == 8 * n
    for i, (t, k, _, _, _, _, menu) in enumerate(calls):
        steps = paths[i]
        assert [u[0] for u in steps] == list(range(2, 17))
        assert t == next((u[0] for u in steps if u[1] >= 0.0025), 16)
        assert k == first_best([v[0] for v in menu])
    return groups["memory"], groups["skip"], sealed, records, calls, flags, paths


def cut(data, idx, length):
    out = [None] * len(data)
    for j in (1, 3, 4, 5):
        out[j] = data[j][idx, : length + (4 if j == 1 else 0)]
    return out


def split(v):
    x, y = v.chunk(2)
    return torch.stack([x, y], 1)


def front(data, core, parts, when):
    # Run exactly two hypotheses up to each check. Do not read a later row.
    m = len(when)
    q = parts[2]
    stop = torch.tensor(when)
    prob = q.new_zeros(m, 20, 4)
    layers = []
    for t in sorted(set(when)):
        idx = torch.where(stop == t)[0]
        segment, history = blocks.stream(
            cut(data, idx, t + 1), core, tuple(v[idx] for v in parts), t + 1
        )
        prob[idx, : t + 1] = mix(segment, segment[..., 10])
        left, right = history[-1][:2]
        layers.append((idx, segment[:, -1], split(left), split(right)))
    order = torch.cat([row[0] for row in layers]).argsort()
    features, left, right = (
        torch.cat([row[j] for row in layers])[order] for j in (1, 2, 3)
    )
    return {
        "left": left,
        "right": right,
        "features": features,
        "stop": stop,
        "prob": prob,
        "when": when,
    }


def join_mass(d, w, full=False):
    l, r = d["left"], d["right"]
    mass = torch.stack([w, 1 - w], 1)[:, :, None, None, None]
    if full:
        joint = (mass.unsqueeze(4) * l.unsqueeze(4) * r.unsqueeze(2)).sum(1)
        return joint.sum(3), norm(joint.sum(1), 2)
    weighted = mass * l
    return weighted.sum(1), norm((weighted.sum(2).unsqueeze(3) * r).sum(1), 2)


def tv_test(d, w, errors):
    l, r = d["left"], d["right"]
    l0, r0 = join_mass(d, w)
    mass = torch.stack([w, 1 - w], 1)[:, :, None, None, None]
    full = (mass.unsqueeze(4) * l.unsqueeze(4) * r.unsqueeze(2)).sum(1)
    small = l0.unsqueeze(3) * r0.unsqueeze(1)
    errors.extend([error(full.sum(1), small.sum(1)), error(full.sum(3), small.sum(3))])
    observed = (full - small).abs().sum((1, 2, 3, 4)) * 0.5
    cause = norm(l, 2)
    c = (cause[:, 0] - cause[:, 1]).abs().sum(1) * 0.5
    wire = (r[:, 0] - r[:, 1]).abs().sum(2) * 0.5
    m = (mass * l).sum(2)
    term = m[:, 0] * m[:, 1] / m.sum(1).clamp_min(1.0e-100)
    closed = (2 * term * c * wire).sum((1, 2))
    errors.append(error(observed, closed))
    assert (observed <= 2 * w * (1 - w) + 1.0e-10).all()
    return observed


def step(data, t, idx, core, l, r, dense):
    # Continue at the original absolute index, including the history of signs.
    obs, mask, tab = [data[j][idx, t] for j in (3, 4, 5)]
    signs = data[1][idx, t + 2 : t + 5, 40].flip(-1)
    scale, lag, fade = l.new_tensor(core[:3]).sigmoid() * l.new_tensor([0.8, 0.8, 0.5])
    prior = l.new_tensor(base.MASS)[None, :, None, None]
    if dense:
        mass = l.unsqueeze(3) * r.unsqueeze(1) * obs[:, None]
        z = mass.sum((1, 2, 3, 4))
        full = mass / z[:, None, None, None, None]
        post, raw = full.sum(3), full.sum(1)
    else:
        post, r, z = state.compact_step(l, r, obs)
        raw = post.sum(1).unsqueeze(2) * r
    assert z.min() > 0
    ans = base.answers(raw, mask, tab)
    now = post.sum((2, 3))
    old = l.sum((2, 3))
    info = torch.stack(
        [torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)],
        1,
    )
    reset = (fade * (info @ l.new_tensor(core[3:])).sigmoid())[:, None, None, None]
    f = base.switches(l, scale, lag, signs)
    edge = f[..., None].expand(-1, -1, -1, 2)
    if dense:
        tmp = (
            full * (1 - reset[..., None])
            + full.sum(1, keepdim=True) * prior[..., None] * reset[..., None]
        )
        moved = state.redistribute(tmp, l.new_full((len(l), 2), 0.1), True)
        kernel = torch.where(
            torch.eye(2, dtype=torch.bool), 1 - edge[..., None], edge[..., None]
        )
        nxt = torch.einsum("bcswi,bcsij->bcswj", moved, kernel)
        left, right = nxt.sum(3), norm(nxt.sum(1), 2)
    else:
        after = post * (1 - reset) + post.sum(1, keepdim=True) * prior * reset
        left, right = state.transport(after, 0.9 * r + 0.1 * state.neighbor(r), edge)
    return left, right, z, ans


def run(data, core, d, w, dense=False, limit=20, track=None):
    l, r = join_mass(d, w, dense)
    stop = d["stop"]
    out = d["prob"][:, :limit].clone()
    start = w.new_zeros(len(w))
    rows = 0
    if track is not None:
        track.append((l, r))
    for t in range(3, limit):
        idx = torch.where(stop < t)[0]
        if not len(idx):
            continue
        a1, a2, z, ans = step(data, t, idx, core, l[idx], r[idx], dense)
        rows += len(idx)
        l = l.index_copy(0, idx, a1)
        r = r.index_copy(0, idx, a2)
        out[idx, t] = ans
        fresh = stop[idx] == t - 1
        start[idx[fresh]] = z[fresh]
        if track is not None:
            track.append((a1, a2, z))
    assert rows == sum(max(0, limit - t - 1) for t in d["when"])
    return out, start, rows


def shifted(x, d, w):
    # Keep both branches. The only change at the boundary is their mixing weight.
    steps = torch.arange(20)[None, :]
    z0, z1 = x[..., 11], x[..., 12]
    after = steps > d["stop"][:, None]
    factor = lambda z: torch.where(after, z, 1.0).cumprod(1)
    p = w[:, None] * factor(z0)
    other = (1 - w[:, None]) * factor(z1)
    return mix(x, torch.where(after, p / (p + other), x[..., 10]))


def at_check(x, d, offset=0):
    return x[torch.arange(len(x)), d["stop"] + offset]


def move(v, u):
    return (2 * torch.logit(u, eps=1.0e-12) - torch.logit(v, eps=1.0e-12)).sigmoid()


class Design:
    def fit(self, *args):
        return {}, {}, []

    def weight(self, d, u, params, invert=False):
        return d["features"][:, 10]

    def controls(self, *args):
        return {}, {}


def hashes(tape):
    return [b.fingerprint(list(step)) for step in tape]


def boundary(data, skip, core, parts, when, design, params):
    d = front(data, core, parts, when)
    basic, _ = blocks.stream(skip, core, parts)
    u = at_check(basic, d)[:, 10]
    w = design.weight(d, u, params)
    assert w.shape == u.shape and w.min() >= 0 and w.max() <= 1
    hist = []
    y, z, rows = run(data, core, d, w, track=hist)
    return d, u, w, hist, y, z, rows, basic


def verify(data, skip, core, parts, when, design, params, errors, x):
    d, u, w, hist, y, z, rows, basic = boundary(
        data, skip, core, parts, when, design, params
    )
    keep = mix(x, x[..., 10])
    errors.append(error(at_check(x, d), d["features"]))
    for i, t in enumerate(when):
        errors.extend(
            [agree(y[i, : t + 1], keep[i, : t + 1]), error(x[i, :t], basic[i, :t])]
        )
    ref = []
    outer, q, _ = state.simulate(
        data, core, parts, blocks.ZERO, state.Rule(), "external", track=ref
    )
    errors.extend([agree(keep, outer), error(q, x[..., 10])])
    check = dict(d)
    for name, k in (("left", 0), ("right", 1)):
        tab = at_check(torch.stack([split(v[k]) for v in ref], 1), d)
        errors.append(error(tab, d[name]))
        check[name] = tab
    check["features"] = at_check(x, d)
    other = design.weight(check, u, params)
    errors.append(error(other, w))
    trace = []
    ext, mass, count = run(data, core, check, other, True, track=trace)
    assert count == rows
    errors.extend([agree(y, ext), error(z, mass)])
    for v, h in zip(hist, trace, strict=True):
        for r, s in zip(v, h, strict=True):
            errors.append(error(r, s))
        errors.extend(
            [
                error(v[0].sum((1, 2, 3)), torch.ones_like(v[0][:, 0, 0, 0])),
                error(v[1].sum(2), torch.ones_like(v[1][:, :, 0])),
            ]
        )
    # Check the post-merge stream again with no access to observations beyond each cut.
    for length in range(4, 20):
        short = cut(data, torch.arange(len(y)), length)
        pred = run(short, core, d, w, limit=length)[0]
        errors.append(agree(y[:, :length], pred))
    v = d["features"][:, 10]
    tv = tv_test(d, w, errors)
    next_x = at_check(x, d, 1)
    za, zb = next_x[:, 11], next_x[:, 12]
    mass = w * za + (1 - w) * zb
    refmass = v * za + (1 - v) * zb
    errors.append(error(mass, z))
    pair = shifted(x, d, w)
    errors.append(agree(at_check(y, d, 1), at_check(pair, d, 1)))
    delta = (at_check(y, d, 1) - at_check(keep, d, 1)).abs().sum(1) * 0.5
    dist = next_x[:, 13]
    errors.append(error(delta, (w - v).abs() * za * zb * dist / (mass * refmass)))
    errors.append(agree(shifted(x, d, v), keep))
    plain, plain_z, _ = run(data, core, d, v)
    errors.extend(
        [error(plain_z, refmass), agree(at_check(plain, d, 1), at_check(keep, d, 1))]
    )
    choices = {
        "memory": y,
        "external": ext,
        "keep": keep,
        "matched": pair,
        "collapse": plain,
    }
    info = {
        "u": u,
        "v": v,
        "w": w,
        "z": z,
        "za": za,
        "zb": zb,
        "tv": tv,
        "delta": delta,
        "gap": dist,
    }
    return d, choices, info, hashes(hist), rows, basic


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Design()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = learned.train(
        first, n, core, coef, learned.Design()
    )
    extra, record, training = design.fit(first, n, core, coef)
    data, skip, sealed, records, calls, flags, paths = sample(first, n, coef, core)
    when = [t[0] for t in calls]
    parts = archive(records, coef)
    errors = []
    (
        x,
        route,
        idx,
        _,
        _,
        _,
    ) = blocks.inspect_route(data, core, parts, params, errors)
    pred, _ = blocks.alternatives(data, core, parts, params, x, idx, avg, fixed, errors)
    pred["router"] = route
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=x.dtype), "memory", 1.0
    )
    d, main, info, signatures, rows, basic = verify(
        data, skip, core, parts, when, design, extra, errors, x
    )
    pred.update(main)
    u, v = info["u"], info["v"]
    for i, (t, k, _, _, prob, answer, _) in enumerate(calls):
        errors.extend(
            [
                abs(float(v[i]) - prob),
                abs(float(u[i]) - flags[i][t - 2][1]),
                agree(x.new_tensor(answer), main["keep"][i, t]),
            ]
        )
    for name, w in (
        ("disabled", u),
        ("reverse", move(v, u)),
        ("hard", (v >= 0.5).to(v.dtype)),
        ("equal", v * 0 + 0.5),
    ):
        pred[name] = run(data, core, d, w)[0]
    pred["skip"] = mix(basic, basic[..., 10])
    pa, _pb, odds = parts
    uniform = torch.full_like(pa, 1.0 / pa[0].numel())
    neutral = front(data, core, (uniform, uniform, odds * 0), when)
    pred["neutral"] = run(
        data, core, neutral, design.weight(neutral, u * 0 + 0.5, extra)
    )[0]
    more, values = design.controls(data, core, d, u, extra, x)
    pred.update(more)
    info.update(values)
    fixed_parts = archive(records, coef, True)
    updated, _ = blocks.stream(data, core, fixed_parts)
    _fresh, changed, detail, restored, count, _ = verify(
        data, skip, core, fixed_parts, when, design, extra, errors, updated
    )
    assert rows == count
    for name in ("memory", "keep", "matched", "collapse"):
        pred["repair_" + name] = changed[name]
    for tag, old, detail0, prior_hash in (
        (False, main["memory"], info, signatures),
        (True, changed["memory"], detail, restored),
    ):
        _d2, u2, w2, hist, again, _z, _, _ = boundary(
            data, skip, core, archive(records, coef, tag), when, design, extra
        )
        assert torch.equal(w2, detail0["w"]) and torch.equal(u2, detail0["u"])
        assert torch.equal(again, old) and hashes(hist) == prior_hash
    for out in pred.values():
        rank(out)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, main["memory"])
    return {
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "checks": calls,
        "opportunities": paths,
        "flags": flags,
        "trust": x[..., 10].tolist(),
        "prior": odds.sigmoid().tolist(),
        "restored": updated[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "info": {k: v.tolist() for k, v in info.items()},
        "corrected": {k: v.tolist() for k, v in detail.items()},
        "rows": [2 * sum(t + 1 for t in when), rows],
        "states": [signatures, restored],
        "errors": errors,
        "fit": coef.tolist(),
        "training": journal,
        "training_extra": record,
        "training_info": training,
        "params": {k: v.tolist() for k, v in params.items()},
        "extra": {k: v.tolist() for k, v in extra.items()},
        "common": {k: v.tolist() for k, v in models.items()},
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
