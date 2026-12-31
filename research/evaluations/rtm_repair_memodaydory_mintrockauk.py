"""Defer the ordinary transition and test evidence on each successive observation."""

import json

import rtm_repair_memodaydory_rainvalleydove as previous_c
import rtm_repair_memodaydory_tidebirchowl as once
import torch
from rtm_repair_memodaydory_citrusbaytern import (
    a,
    agree,
    archive,
    at_check,
    base,
    blocks,
    cut,
    error,
    front,
    join_mass,
    learned,
    mix,
    move,
    norm,
    rank,
    run,
    split,
    state,
    targets,
)
from rtm_repair_memodaydory_pinemoorhawk import sample

SEEDS = range(364301001, 364301009)


class Rule(once.Rule):
    tags = once.Rule.tags + ("prev", "local_fit")

    def predict(self, kind, data, core, d, u, x, param):
        if kind == "prev":
            return once.Rule().predict("write", data, core, d, u, x, param)
        if kind in ("old_b", "post_only", "common", "previous"):
            return super().predict(kind, data, core, d, u, x, param)
        spec = self.coefficients(d, u, param, blind=kind == "masked_fit")
        if kind == "separate":
            return paired(self, data, core, d, spec)[0]
        assert kind in ("write", "masked_fit", "local_fit")
        return roll(self, data, core, d, spec, read_only=kind == "local_fit")[0]

    def controls(self, data, core, d, u, params, x):
        out = {
            k: self.predict(k, data, core, d, u, x, w)
            for k, w in params.items()
            if k != "write"
        }
        w = params["write"]
        v, p, g = self.coefficients(d, u, w)
        for key, t in (("off_signal", u), ("flip_signal", move(v, u))):
            out[key] = roll(self, data, core, d, self.coefficients(d, u, w, t))[0]
        out["negate"] = roll(self, data, core, d, (v, p, -g))[0]
        out["live_only"] = roll(self, data, core, d, (v, p, g), read_only=True)[0]
        out["once"] = once.roll(once.Rule(), data, core, d, (v, p, g))[0]
        return out, {}


def advance(data, t, idx, core, l, raw_joint, dense):
    # Continue at the original absolute index, including the history of signs.
    mask, tab = [data[j][idx, t] for j in (4, 5)]
    signs = data[1][idx, t + 2 : t + 5, 40].flip(-1)
    scale, lag, fade = l.new_tensor(core[:3]).sigmoid() * l.new_tensor([0.8, 0.8, 0.5])
    prior = l.new_tensor(base.MASS)[None, :, None, None]
    if dense:
        mass = l.unsqueeze(3) * raw_joint.unsqueeze(1)
        z = mass.sum((1, 2, 3, 4))
        full = mass / z[:, None, None, None, None]
        post, raw = full.sum(3), full.sum(1)
    else:
        post, r, z = state.compact_step(l, raw_joint, torch.ones_like(raw_joint))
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
        moved = tmp
        kernel = torch.where(
            torch.eye(2, dtype=torch.bool), 1 - edge[..., None], edge[..., None]
        )
        nxt = torch.einsum("bcswi,bcsij->bcswj", moved, kernel)
        left, right = nxt.sum(3), norm(nxt.sum(1), 2)
    else:
        after = post * (1 - reset) + post.sum(1, keepdim=True) * prior * reset
        left, right = state.transport(after, r, edge)
    return left, right, z, ans


def roll(rule, data, core, d, spec, dense=False, limit=20, track=None, read_only=False):
    v, p, g = spec
    l, r = join_mass(d, v, dense)
    stop = d["stop"]
    out = d["prob"][:, :limit].clone()
    rows = 0
    evidence = torch.ones_like(out[..., 0])
    if track is not None:
        track.append((l, r))
    for t in range(3, limit):
        idx = torch.where(stop < t)[0]
        if not len(idx):
            continue
        fresh = (stop[idx] == t - 1)[:, None, None, None]
        prior = torch.where(fresh, p[idx], p.new_full((), 0.1))
        obs = data[3][idx, t]
        raw = rule.packet(r[idx], obs, prior, g[idx], dense)
        if read_only:
            joint = raw * l[idx].sum(1)[:, :, None, :]
            prob = base.answers(
                joint / joint.sum((1, 2, 3), keepdim=True),
                data[4][idx, t],
                data[5][idx, t],
            )
            raw = rule.packet(r[idx], obs, prior, torch.zeros_like(g[idx]), dense)
        a1, a2, mass, ans = advance(data, t, idx, core, l[idx], raw, dense)
        if read_only:
            ans = prob
        rows += len(idx)
        l = l.index_copy(0, idx, a1)
        r = r.index_copy(0, idx, a2)
        out[idx, t] = ans
        evidence[idx, t] = mass
        if track is not None:
            track.append((a1, a2, mass))
    assert rows == sum(max(0, limit - t - 1) for t in d["when"])
    return out, evidence, rows


def paired(rule, data, core, d, spec):
    v, p, g = spec
    x, za, _ = roll(rule, data, core, d, (torch.ones_like(v), p, g))
    y, zb, _ = roll(rule, data, core, d, (torch.zeros_like(v), p, g))
    m = v[:, None] * za.cumprod(1)
    n = (1 - v[:, None]) * zb.cumprod(1)
    assert (m + n).min() > 0
    return (
        mix(torch.cat([x, y], -1), m / (m + n)),
        at_check(za, d, 1),
        at_check(zb, d, 1),
    )


def boundary(data, skip, core, parts, when, design, params):
    d = front(data, core, parts, when)
    basic, _ = blocks.stream(skip, core, parts)
    u = at_check(basic, d)[:, 10]
    spec = design.coefficients(d, u, params["write"])
    hist = []
    y, z, rows = roll(design, data, core, d, spec, track=hist)
    return d, u, spec[0], hist, y, z, rows, basic


def compare(track, reference, errors, start=0):
    for frame, b in zip(track[start:], reference[start:], strict=True):
        for x, y in zip(frame, b, strict=True):
            errors.append(error(x, y))
        errors.extend(
            [
                error(frame[0].sum((1, 2, 3)), torch.ones_like(frame[0][:, 0, 0, 0])),
                error(frame[1].sum(2), torch.ones_like(frame[1][:, :, 0])),
            ]
        )


def verify(data, skip, core, parts, when, design, params, errors, x):
    d, u, v, hist, y, m, rows, basic = boundary(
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
        tab = at_check(torch.stack([split(vv[k]) for vv in ref], 1), d)
        errors.append(error(tab, d[name]))
        check[name] = tab
    check["features"] = at_check(x, d)
    trace = []
    w = params["write"]
    ext, mass, count = roll(
        design, data, core, check, design.coefficients(check, u, w), True, track=trace
    )
    assert count == rows
    errors.extend([agree(y, ext), error(m, mass)])
    compare(hist, trace, errors)
    spec = design.coefficients(d, u, w)
    _, p, g = spec
    for length in range(4, 20):
        short = cut(data, torch.arange(len(y)), length)
        pred = roll(design, short, core, d, spec, limit=length)[0]
        errors.append(agree(pred, y[:, :length]))
    null = (v, p, torch.zeros_like(g))
    delay = []
    base, mb, rows0 = roll(design, data, core, d, null, track=delay)
    early = []
    pre = design.prior(d, p)
    original, z0, rows1 = run(data, core, pre, v, track=early)
    assert rows == rows0 == rows1
    canonical = [delay[0]] + [
        (l, 0.9 * r + 0.1 * state.neighbor(r), z) for l, r, z in delay[1:]
    ]
    compare(canonical, early, errors, 1)
    literal, tape = [], []
    direct, dz, _ = once.roll(once.Rule(), data, core, d, null, track=literal)
    answers, zz, _ = roll(design, data, core, d, spec, read_only=True, track=tape)
    errors.extend(
        [
            agree(direct, base),
            error(mb, dz),
            error(mb, zz),
            agree(at_check(answers, d, 1), at_check(y, d, 1)),
        ]
    )
    compare(delay, tape, errors)
    compare(canonical, literal, errors, 1)
    errors.extend([agree(base, original), error(z0, at_check(mb, d, 1))])
    pair, za, zb = paired(design, data, core, d, spec)
    dual, da, db = previous_c.dual(data, core, pre, v)
    z = at_check(m, d, 1)
    errors.extend(
        [
            error(z, z0),
            error(za, da),
            error(zb, db),
            error(z, v * za + (1 - v) * zb),
            agree(at_check(base, d, 1), at_check(dual, d, 1)),
        ]
    )
    plain = run(data, core, d, v)[0]
    errors.append(agree(at_check(plain, d, 1), at_check(keep, d, 1)))
    only = (torch.arange(20)[None, :] == d["stop"][:, None] + 1)[..., None]
    one = lambda a, b: torch.where(only, a, b)
    predictions = {
        "memory": y,
        "external": ext,
        "matched": pair,
        "keep": keep,
        "collapse": plain,
        "inactive": base,
        "early": original,
        "dual_plain": dual,
        "answer_only": one(y, base),
        "state_only": one(base, y),
    }
    info = {
        "u": u,
        "v": v,
        "w": v,
        "z": z,
        "za": za,
        "zb": zb,
        "p": p.flatten(),
        "gain": g.flatten(1).abs().mean(-1),
        "delta": 0.5 * (at_check(y, d, 1) - at_check(base, d, 1)).abs().sum(1),
        "split": 0.5 * (at_check(y, d, 1) - at_check(pair, d, 1)).abs().sum(1),
    }
    return d, predictions, info, previous_c.hashes(hist), rows, basic


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = Rule()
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
    data, skip, sealed, records, calls, flags, paths, visits, gap = sample(
        first, n, coef, core
    )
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
    missing, _ = blocks.stream(skip, core, (uniform, uniform, odds * 0))
    missing_u = at_check(missing, neutral)[:, 10]
    pred["neutral"] = roll(
        design,
        data,
        core,
        neutral,
        design.coefficients(neutral, missing_u, extra["write"]),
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
        assert torch.equal(again, old) and previous_c.hashes(hist) == prior_hash
    for out in pred.values():
        rank(out)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, main["memory"])
    return {
        "search": visits,
        "stream_error": gap,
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
