"""Learn a trust adjustment conditional on interpretation and mode at one boundary."""

import json

import rtm_repair_memodaydory_mossbeachibis as single
import torch
from rtm_repair_memodaydory_citrusbaytern import (
    a,
    agree,
    archive,
    at_check,
    b,
    blocks,
    cut,
    error,
    front,
    join_mass,
    learned,
    mix,
    move,
    rank,
    run,
    sample,
    shifted,
    split,
    state,
    targets,
    tv_test,
)

SEEDS = range(360501001, 360501009)


def conditional(d, v, g, dense=False):
    # Each interpretation/mode retains its total mass. No change to R given h,s,m.
    l, r = d["left"], d["right"]
    prior = torch.stack([v, 1 - v], 1)[:, :, None, None, None]
    original = prior * l
    scores = torch.stack([g.exp(), torch.ones_like(g)], 1)
    if dense:
        full = original.unsqueeze(4) * r.unsqueeze(2)
        updated = full * scores[:, :, None, :, None, :]
        total = full.sum((1, 2, 4), keepdim=True)
        joint = (
            updated * total / updated.sum((1, 2, 4), keepdim=True).clamp_min(1.0e-100)
        )
        after = joint.sum(4)
    else:
        mass = original.sum(2)
        total = mass.sum(1, keepdim=True)
        denom = (mass * scores).sum(1, keepdim=True).clamp_min(1.0e-100)
        after = original * (total * scores / denom).unsqueeze(2)
    assert (original.sum((1, 2)) - after.sum((1, 2))).abs().max() < 1.0e-10
    weights = after.sum((2, 3, 4))
    scale = weights[:, :, None, None, None]
    new_l = torch.where(scale > 0, after / scale.clamp_min(1.0e-100), l)
    assert (weights.sum(1) - 1).abs().max() < 1.0e-10
    return dict(d, left=new_l), weights[:, 0]


def dual(data, core, d, w):
    answers = []
    masses = []
    for p in (torch.ones_like(w), torch.zeros_like(w)):
        track = []
        prob, _z, _ = run(data, core, d, p, track=track)
        answers.append(prob)
        values = []
        step = iter(track[1:])
        for t in range(20):
            active = torch.where(d["stop"] < t)[0]
            current = torch.ones_like(w)
            if len(active):
                current = current.index_copy(0, active, next(step)[2])
            values.append(current)
        assert next(step, None) is None
        masses.append(torch.stack(values, 1))
    z0, z1 = masses
    a0 = w[:, None] * z0.cumprod(1)
    a1 = (1 - w[:, None]) * z1.cumprod(1)
    weights = a0 / (a0 + a1)
    return mix(torch.cat(answers, -1), weights), at_check(z0, d, 1), at_check(z1, d, 1)


class Design:
    def apply(self, d, u, param, v=None, sign=1, blind=False, dense=False):
        if v is None:
            v = d["features"][:, 10]
        if blind:
            u = v = torch.full_like(v, 0.5)
        f = single.inputs(d, u, v)
        if blind:
            f[:, 8:13] = 0.5
        g = sign * blocks.residual(f, param).reshape(-1, 2, 2).tanh()
        return conditional(d, v, g, dense)

    def predict(self, kind, data, core, d, u, x, param):
        if kind in ("old_b", "post_only"):
            return single.Rule().predict(
                "write" if kind == "old_b" else kind, data, core, d, u, x, param
            )
        local, w = self.apply(d, u, param, blind=kind == "masked_fit")
        if kind == "separate":
            return dual(data, core, local, w)[0]
        return run(data, core, local, w)[0]

    def fit(self, first, n, core, coef):
        data, d, u, x, y = single.train_batch(first, n, coef, core)
        mask = single.later(d)
        params, records = {}, {}
        for tag in ("write", "separate", "old_b", "masked_fit", "post_only"):

            def obj(w, kind=tag):
                val = self.predict(kind, data, core, d, u, x, w)
                return blocks.cost(val, y)[mask].mean()

            params[tag], records[tag] = blocks.fit(blocks.init(60), obj)
        return params, records, d["when"]

    def controls(self, data, core, d, u, params, x):
        out = {
            k: self.predict(k, data, core, d, u, x, w)
            for k, w in params.items()
            if k != "write"
        }
        v = d["features"][:, 10]
        alt = {}
        for k, signal, sign in (
            ("off_signal", u, 1),
            ("flip_signal", move(v, u), 1),
            ("negate", v, -1),
        ):
            local, w = self.apply(d, u, params["write"], signal, sign)
            out[k] = run(data, core, local, w)[0]
            alt[k] = w
        return out, alt


def hashes(tape):
    return [b.fingerprint(list(step)) for step in tape]


def boundary(data, skip, core, parts, when, design, params):
    d = front(data, core, parts, when)
    basic, _ = blocks.stream(skip, core, parts)
    u = at_check(basic, d)[:, 10]
    local, w = design.apply(d, u, params["write"])
    assert w.shape == u.shape and w.min() >= 0 and w.max() <= 1
    hist = []
    y, z, rows = run(data, core, local, w, track=hist)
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
    extdata, other = design.apply(check, u, params["write"], dense=True)
    local, wt = design.apply(d, u, params["write"])
    errors.extend([error(wt, w), error(local["left"], extdata["left"])])
    errors.append(error(other, w))
    trace = []
    ext, mass, count = run(data, core, extdata, other, True, track=trace)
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
        pred = run(short, core, local, w, limit=length)[0]
        errors.append(agree(y[:, :length], pred))
    v = d["features"][:, 10]
    tv = tv_test(local, w, errors)
    inactive, w0 = conditional(d, v, v.new_zeros(len(v), 2, 2))
    errors.extend([error(v, w0), error(inactive["left"], d["left"])])
    errors.append(agree(run(data, core, inactive, w0)[0], run(data, core, d, v)[0]))
    next_x = at_check(x, d, 1)
    pair, za, zb = dual(data, core, local, w)
    mass = w * za + (1 - w) * zb
    refmass = v * next_x[:, 11] + (1 - v) * next_x[:, 12]
    errors.append(error(mass, z))
    errors.append(agree(at_check(y, d, 1), at_check(pair, d, 1)))
    delta = (at_check(y, d, 1) - at_check(keep, d, 1)).abs().sum(1) * 0.5
    dist = next_x[:, 13]
    # Compare single-table outcome to the correctly conditioned dual, not a scalar shift.
    before0, before1 = join_mass(d, v)
    new0, new1 = join_mass(local, w)
    errors.append(error(before0.sum(1), new0.sum(1)))
    amount = 0.5 * (before0.sum(1)[:, :, None, :] * (before1 - new1)).abs().sum(
        (1, 2, 3)
    )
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
        "wire": amount,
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
    empty, half = design.apply(neutral, u * 0 + 0.5, extra["write"])
    pred["neutral"] = run(data, core, empty, half)[0]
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
