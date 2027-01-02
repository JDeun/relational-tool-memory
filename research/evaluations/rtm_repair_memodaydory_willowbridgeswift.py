"""Limit adverse transfers under either sign before writing memory."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_cedarvalekite import (
    alternate467,
    basis_select467,
    choices467,
    directions467,
    feasible467,
    project_wire467,
    reference467,
    signal467,
)
from rtm_repair_memodaydory_firhavenlark import split_sources
from rtm_repair_memodaydory_goldbirchrail import (
    edges466,
    expand466,
    filtered466,
    partial466,
    read466,
)
from rtm_repair_memodaydory_juniperbrooktern import (
    N0,
    N1,
    Conditional,
    Projection,
    Shared,
    a,
    acquire,
    agree,
    archive,
    arena,
    blocks,
    close,
    counts,
    examples,
    fingerprint,
    flip,
    forward,
    learned,
    mix,
    normalize,
    opening,
    prior,
    rank,
    revise,
    targets,
    tick,
    train,
    training,
)


def contrast467(u, choices):
    m = (u / u.sum(1, keepdim=True).clamp_min(1.0e-30)).amin(-1, keepdim=True)
    total = m.sum(1, keepdim=True)
    mean = (m * choices).sum(1, keepdim=True) / total.clamp_min(1.0e-30)
    centered = choices - mean
    shifted = m * centered
    var = (centered * shifted).sum(1, keepdim=True)
    cov = (centered * shifted.flip(-1)).sum(1, keepdim=True)
    scale = torch.where(var > 1.0e-18, cov / var.clamp_min(1.0e-18), 0.0)
    axis = shifted - shifted.flip(-1) * scale.flip(-1)
    size = axis.square().sum(1, keepdim=True).sqrt()
    return torch.where(size > 1.0e-12, axis / size.clamp_min(1.0e-12), 0.0)


SEEDS = range(430301001, 430301009)


def guard467(lo, hi, coeff, target):
    valid = coeff.abs() > 1.0e-12
    other = 2 * target.unsqueeze(2) / torch.where(valid, coeff, 1.0).unsqueeze(-1)
    lower = torch.where(valid.unsqueeze(-1), other.clamp_max(0.0), -torch.inf).amax(-2)
    upper = torch.where(valid.unsqueeze(-1), other.clamp_min(0.0), torch.inf).amin(-2)
    return torch.maximum(lo, lower), torch.minimum(hi, upper)


def predict_axis467(x, y, edge, choices, key):
    u = (x * y.sum(3).unsqueeze(2)).sum(1).clamp_min(0.0)
    w = (y * x.sum(2).unsqueeze(3)).sum(1).clamp_min(0.0) / u.sum(1).unsqueeze(
        2
    ).clamp_min(1.0e-30)
    d = directions467(u, edge, choices)
    if key in ("orthogonal", "parallel", "robust"):
        d = torch.cat([d, contrast467(u, choices)], -1)
    lo, hi = feasible467(u, w, d)
    target = signal467(x, y, u, w, choices)
    coeff = torch.einsum("bcsj,bcsv->bsvj", choices, d)
    floor, ceiling = lo, hi
    if key in ("restricted", "robust"):
        lo, hi = guard467(lo, hi, coeff, target)
    den = coeff.square().sum(-1, keepdim=True)
    z = torch.einsum("bsvj,bsjk->bsvk", coeff, target) / den.clamp_min(1.0e-24)
    z = torch.where(den > 1.0e-24, z, 0.0)
    g = project_wire467(z, lo, hi)
    err = (
        (target.unsqueeze(2) - coeff.unsqueeze(-1) * g.unsqueeze(-2))
        .square()
        .sum((-1, -2))
    )
    use = (err <= err.amin(-1, keepdim=True) + 1.0e-15).long().argmax(-1)
    return u, w, d, g, use, z, floor, ceiling, target, err


def compress467(x, y, edge, core, key="transfer"):
    choices = choices467(edge, core)
    u, w, d, g, use, _z, lo, hi, target, err = predict_axis467(x, y, edge, choices, key)
    if key in ("unweighted", "parallel"):
        g, use = alternate467(x, y, u, w, d, lo, hi)
        coeff = torch.einsum("bcsj,bcsv->bsvj", choices, d)
        err = (
            (target.unsqueeze(2) - coeff.unsqueeze(-1) * g.unsqueeze(-2))
            .square()
            .sum((-1, -2))
        )
    elif key == "current":
        use = torch.zeros_like(use)
    elif key == "expected":
        use = torch.full_like(use, 3)
    else:
        assert key in ("transfer", "orthogonal", "restricted", "robust")
    axis, row = basis_select467(d, g, use)
    # For a sign-inverted intervention keep the direction, reverse g and reproject.
    inv = project_wire467(
        -row, basis_select467(d, lo, use)[1], basis_select467(d, hi, use)[1]
    )
    return u, w, axis, row, inv, use, err


def dense467(joint, edge, core, key="transfer"):
    # Recompute directly from the full joint by representing each cause as a component.
    x = torch.eye(9, dtype=joint.dtype, device=joint.device)[
        None, :, :, None, None
    ].expand(len(joint), 9, 9, 2, 2)
    return compress467(x, joint, edge, core, key)


def switch467(x, y, edge, core, key="transfer"):
    wires = 0.9 * y + 0.05 * (y[:, :, :, N0, :] + y[:, :, :, N1, :])
    on = x * edge[:, None, :, :, None]
    return compress467(
        torch.cat([x - on, on.flip(-1)], 1),
        torch.cat([wires, wires.flip(-1)], 1),
        edge,
        core,
        key,
    )


def material467(state, kind="use"):
    u, w, d, g, negative = state[:5]
    if kind == "inverse":
        g = negative
    if kind == "drop":
        g = g * 0
    theta = u.new_tensor([1.0, -1.0]).expand(len(u), 2, 2)
    return (u, w, d, g, theta)


def initial467(data, core, init, when, key="transfer"):
    # Keep the two incoming products for each of the six hypotheses until projection.
    weights, p = init
    n = len(p)
    left = (
        p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    )
    right = arena.norm(p, 3)
    start = weights.clone()
    after = torch.empty_like(start)
    leaves = p.new_zeros(n, 6, 2, 9, 2, 2)
    channels = p.new_zeros(n, 6, 2, 2, 10, 2)
    edge = p.new_zeros(n, 9, 2)
    prefix = p.new_zeros(n, 20, 4)
    for t in range(int(when.max()) + 1):
        ids = (when >= t).nonzero().flatten()
        idx = ids.repeat_interleave(6)
        l, v = left[ids].flatten(0, 1), right[ids].flatten(0, 1)
        u, w, z, ans = arena.step(data, t, idx, core, l, v, False)
        q = normalize(start[ids] * z.view(-1, 6))
        prefix[ids, t] = (ans.view(-1, 6, 4) * q[:, :, None]).sum(1)
        left[ids] = u.unflatten(0, (-1, 6))
        right[ids] = w.unflatten(0, (-1, 6))
        start[ids] = q
        end = when[ids] == t
        if end.any():
            done = ids[end]
            hit = end.repeat_interleave(6)
            a1, a2 = split_sources(data, t, idx[hit], core, l[hit], v[hit])
            leaves[done] = a1.unflatten(0, (-1, 6))
            channels[done] = a2.unflatten(0, (-1, 6))
            edge[done] = edges466(left[done, 0], core, tick(data, done, t)[0])
            after[done] = q[end]
    x = (leaves * after[:, :, None, None, None, None]).flatten(1, 2)
    y = channels.flatten(1, 2)
    state = compress467(x, y, edge, core, key)
    alt = compress467(left * after[:, :, None, None, None], right, edge, core, key)
    return prefix, state, alt, edge


def trace467(n, like, size, width):
    return {
        k: like.new_zeros(n, size, *shape)
        for k, shape in (
            ("d", (9, 2)),
            ("g", (2, 10)),
            ("use", (2,)),
            ("err", (2, width)),
            ("rho", ()),
            ("z", ()),
        )
    }


def material_mode467(info, mode, age):
    u, w, d, g, h = material467(info, mode)
    if mode == "first":
        g = g * (age == 1)[:, None, None]
    if mode == "later":
        g = g * (age > 1)[:, None, None]
    return u, w, d, g, h


def forward467(
    core,
    data,
    when,
    prefix,
    initial,
    mode="use",
    size=20,
    force=None,
    dense=False,
    key="transfer",
):
    info = tuple(v.clone() for v in initial)
    result = prefix[:, :size].clone()
    n = len(when)
    logs = trace467(n, prefix, size, initial[-1].shape[-1])
    hashes = []
    local = prefix.clone()
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            hashes.append(None)
            continue
        sign, mask, table, obs = tick(data, ids, t)
        before = partial466(info, ids)
        material = material_mode467(before, mode, t - when[ids])
        edge = edges466(before[0], core, sign)
        if dense:
            joint = expand466(material[:4], material[-1])
            assert joint.amin() >= -1.0e-10
            ans, z, rho, moved = base.transition(
                base.Policy(),
                core,
                sign,
                mask,
                table,
                obs,
                prefix.new_zeros(len(ids), 32),
                joint=joint,
            )
            packed = dense467(moved, edge, core, key)
        else:
            x, y, raw, z, rho = filtered466(
                material, obs, core, None if force is None else force[ids, t]
            )
            packed = switch467(x, y, edge, core, key)
            ans = read466(raw, mask, table)
        if mode == "drop" and force is None:
            local[ids[when[ids] == t - 1], t] = ans[when[ids] == t - 1]
            if t + 1 < size:
                untreated = material_mode467(before, "use", t - when[ids])
                a, b, *_ = filtered466(untreated, obs, core)
                moved = switch467(a, b, edge, core, key)
                _, next_mask, next_table, event = tick(data, ids, t + 1)
                raw = moved[0].sum(1).unsqueeze(2) * moved[1] * event
                raw = raw / raw.sum((1, 2, 3), keepdim=True)
                local[ids, t + 1] = read466(raw, next_mask, next_table)
        result[ids, t] = ans
        for k, v in zip(
            ("d", "g", "use", "err", "rho", "z"),
            (*material[2:4], before[5].to(z.dtype), before[6], rho, z),
            strict=True,
        ):
            logs[k][ids, t] = v
        hashes.append(fingerprint(ids, *packed, material[3], rho, z, ans))
        for dest, src in zip(info, packed, strict=True):
            dest[ids] = src
    return result, logs, hashes, local[:, :size]


def research467(scheme, data, core, public, calls, coef, pred, errors):
    when = torch.tensor([a[0] for a in calls])
    index = torch.arange(len(when))

    def build(records, controls):
        init = prior(records, coef)
        prefix, state, alt, edge = initial467(data, core, init, when, scheme)
        standard = opening(data, core, init, when)
        close(prefix, standard[0])
        ref = dense467(standard[-1], edge, core, scheme)
        for left, right in zip(state, ref, strict=True):
            close(left, right)
        for left, right in zip(
            alt, dense467(standard[-2], edge, core, scheme), strict=True
        ):
            close(left, right)
        params = core, data, when, prefix, state

        def run(**kw):
            return forward467(*params, key=scheme, **kw)

        path, logs, hashes, _ = run()
        external, trace, _, _ = forward467(
            core, data, when, prefix, ref, key=scheme, dense=True
        )
        errors.append(close(path, external))
        for k in logs:
            close(logs[k], trace[k])
        if controls:
            pred["triplet"] = path
            pred["triplet_check"] = external
            neutral, baseline, _, instant = run(mode="drop")
            errors.append(close(neutral, pred["neutral"]))
            pred["instant"] = instant
            pred["locked"] = run(force=baseline["rho"])[0]
            pred["rho_only"] = run(mode="drop", force=logs["rho"])[0]
            for key, mode in (
                ("first_only", "first"),
                ("no_first", "later"),
                ("inverse", "inverse"),
            ):
                pred[key] = run(mode=mode)[0]
            pred["mixed_start"] = forward467(core, data, when, prefix, alt, key=scheme)[
                0
            ]
            for key in (
                "current",
                "expected",
                "unweighted",
                "transfer",
                "parallel",
                "orthogonal",
                "restricted",
            ):
                variant = initial467(data, core, init, when, key)[1]
                pred[key] = forward467(core, data, when, prefix, variant, key=key)[0]
            reference467(core, data, init, when, pred)
            close(path[index, when + 1], neutral[index, when + 1])
            for key in ("first_only", "instant"):
                close(path[index, when + 2], pred[key][index, when + 2])
            close(neutral[index, when + 2], pred["no_first"][index, when + 2])
            for size in range(1, 21):
                cut = arena.cut(data, index, size)
                partial, signal, tag, _ = forward467(
                    core, cut, when, prefix, state, size=size, key=scheme
                )
                assert tag == hashes[:size] and torch.equal(partial, path[:, :size])
                for k, v in logs.items():
                    assert torch.equal(v[:, :size], signal[k])
        return path, hashes, logs

    path, h, m = build(public, True)
    info = {
        "name": scheme,
        "hashes": h,
        "signals": {k: v.tolist() for k, v in m.items()},
    }

    def correction(records):
        clean = [flip(v[0], v[1]) for v in records]
        fixed, ch, cs = build(clean, False)
        for source, previous, digest, signals in (
            (public, path, h, m),
            (clean, fixed, ch, cs),
        ):
            again, tags, log = build(source, False)
            assert tags == digest and torch.equal(again, previous)
            for k in signals:
                assert torch.equal(signals[k], log[k])
        info.update(corrected=ch)
        return fixed

    return info, correction


@torch.no_grad()
def study(seeds, scheme=None):
    policy = old.Policy()
    scheme = scheme or "robust"
    design = Projection()
    clock = Conditional()

    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    batch, certificate = examples(first, n, coef, core, clock)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), batch
    )
    extra, diary, witness = training(batch)
    data, skip, sealed, records, calls, signals, paths, options, reader = acquire(
        first, n, coef, core, clock
    )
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
    pred["pooled"] = base.old.full.explicit(data, core)[0]
    basic, _ = blocks.stream(skip, core, parts)
    pred["skip"] = mix(basic, basic[..., 10])
    for i, (t, _, _, _, prob, answer, _) in enumerate(calls):
        errors.extend(
            [
                abs(float(x[i, t, 10]) - prob),
                agree(x.new_tensor(answer), pred["weighted"][i, t]),
            ]
        )
    assert torch.equal(skip[3], data[7])
    pred["shared"] = Shared().run(x, extra["shared"])[0]
    pred["short_fit"] = base.short_path(x, extra["short_fit"])

    public = [r[0] for r in records]
    assert max(errors) < 1.0e-10
    action = forward(data, core, coef, public, calls, design, pred, errors, options)
    assert torch.equal(torch.stack(reader.trace, 1), pred["memory"])
    log, repair = revise(policy, data, core, public, calls, coef, pred, errors)
    interaction, correct = research467(
        scheme, data, core, public, calls, coef, pred, errors
    )
    for value in pred.values():
        rank(value)
    trust = x[..., 10].tolist()
    details, states = action(records)
    pred["repair_updated"] = repair(records)
    rank(pred["repair_updated"])
    pred["repair_triplet"] = correct(records)
    rank(pred["repair_triplet"])
    assert reader.states == states[0] and reader.rows == details["rows"]
    assert max(errors) < 1.0e-10
    gold = targets(sealed, pred["memory"])
    z = {
        "search": counts(calls),
        "stream_error": max(errors),
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "checks": calls,
        "options": options,
        "trust": trust,
        "damage": [sum(bits) for _, bits, _ in records],
        "states": states,
        "errors": errors,
        "fit": coef.tolist(),
        "training": journal,
        "design": {
            "plan": design.name,
            "training": diary,
            "weights": {k: v.tolist() for k, v in extra.items()},
            "witness": witness,
        },
        "details": details,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
    }

    z.update(
        interaction=interaction,
        method=policy.name,
        log=log,
        clock=certificate,
        signals=signals,
        paths=paths,
    )
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
