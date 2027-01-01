"""Preserve conditional wire-stage memory through a single observed intervention."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainbirchtern as phase
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_amberbrooklark import research468
from rtm_repair_memodaydory_goldbirchrail import edges466, read466
from rtm_repair_memodaydory_juniperbrooktern import (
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
    prior,
    rank,
    revise,
    targets,
    tick,
    train,
    training,
)
from rtm_repair_memodaydory_northorchardwren import (
    basis_select467,
    choices467,
    compress467,
    contrast467,
    dense467,
    directions467,
    expand467,
    filtered467,
    material467,
    project_wire467,
    research467,
    separate467,
    separate_bounds467,
)
from rtm_repair_memodaydory_stonearchvireo import lift468

SEEDS = range(434101001, 434101009)


def read_phase469(state):
    # Preserve both sign and bit. Only the wiring is visible to the readout.
    out = state[..., 18:, :].clone()
    out[..., phase.ACTIVE, :] += state[..., :9, :]
    out[..., phase.FIRST, :] += state[..., 9:18, :]
    return out


def advance_phase469(q, u, v):
    # q is [batch, ..., 28, bit]. Rates are shared across causes and signs.
    dims = [len(q)] + [1] * (q.ndim - 1)
    m = u.view(dims) * q[..., :9, :]
    n = v.view(dims) * q[..., 9:18, :]
    res = q.clone()
    res[..., :9, :] -= m
    res[..., 9:18, :] += m - n
    res[..., 18 + phase.ACTIVE, :] += 0.5 * n
    res[..., 18 + phase.SECOND, :] += 0.5 * n
    return res


def rates469(old, post, sign, coef):
    before = read_phase469(old).sum((1, 3))
    now = read_phase469(post).sum((1, 3))
    # match uses equality of the two most recently observed signs.
    x = torch.stack(
        [
            torch.ones_like(sign[:, 0]),
            now.square().sum(1),
            (now - before).abs().sum(1),
            sign[:, 0] * sign[:, 1],
        ],
        1,
    )
    return (x @ coef + post.new_tensor(phase.m.LOGIT)).sigmoid()


def transport469(x, y, f, u, v):
    q = advance_phase469(y, u, v)
    t = x * f[:, None, :, :, None]
    return torch.cat([x - t, t.flip(-1)], 1), torch.cat([q, q.flip(-1)], 1)


def fact_phase469(state, obs, core, sign, coef):
    left, w, _d, _g = state
    x, y, raw, z, rho = filtered467(state, obs[:, :, phase.LABEL, :], core)
    rates = rates469(left.sum(1).unsqueeze(2) * w, raw, sign, coef)
    edge = edges466(left, core, sign)
    m, n = transport469(x, y, edge, rates[:, 0], rates[:, 1])
    return m, n, read_phase469(raw), z, rho, rates, edge


def dense_phase469(joint, obs, core, sign, coef):
    # Explicit full distribution, computed without the factor-pair operator.
    old = joint.sum((2, 3, 4))
    mass = joint * obs[:, None, :, phase.LABEL, :]
    z = mass.flatten(1).sum(1)
    post = mass / z[:, None, None, None, None]
    now = post.sum((2, 3, 4))
    x = torch.stack(
        (torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)),
        1,
    )
    rho = (
        0.5
        * post.new_tensor(core[2]).sigmoid()
        * (x @ post.new_tensor(core[3:])).sigmoid()
    )
    raw = post.sum(1)
    rates = rates469(joint.sum(1), raw, sign, coef)
    moved = advance_phase469(base.reset(post, rho), rates[:, 0], rates[:, 1])
    edge = edges466(joint, core, sign)
    swapped = moved * edge[:, :, :, None, None]
    return moved - swapped + swapped.flip(-1), read_phase469(raw), z, rho, rates, edge


def compress469(x, y, edge, core, key="two_bit"):
    choices = choices467(edge, core)
    u = (x * y.sum(3).unsqueeze(2)).sum(1).clamp_min(0.0)
    w = (y * x.sum(2).unsqueeze(3)).sum(1).clamp_min(0.0) / u.sum(1).unsqueeze(
        2
    ).clamp_min(1.0e-30)
    d = torch.cat([directions467(u, edge, choices), contrast467(u, choices)], -1)
    lo, hi = separate_bounds467(u, w, d)
    target = separate467(x, y, u, w, choices)
    coeff = torch.einsum("bcsj,bcsv->bsvj", choices, d)
    if key == "restore_b":
        z = separate467(x, y, u, w, d)
    else:
        den = coeff.square().sum(-1, keepdim=True).unsqueeze(-1)
        z = torch.einsum("bsvj,bsjik->bsvik", coeff, target) / den.clamp_min(1.0e-24)
        z = torch.where(den > 1.0e-24, z, 0.0)
    if key == "common_b":
        same = project_wire467(z.mean(-2), lo.amax(-2), hi.amin(-2))
        g = same.unsqueeze(-2).expand_as(z)
    else:
        assert key in ("restore_b", "two_bit")
        g = project_wire467(z, lo, hi)
    e = target.unsqueeze(2) - coeff[..., None, None] * g.unsqueeze(3)
    err = e.square().sum((-1, -2, -3))
    loss = ((g - 2 * z) * g).sum((-1, -2)) if key == "restore_b" else err
    use = (loss <= loss.amin(-1, keepdim=True) + 1.0e-15).long().argmax(-1)

    def pick(rows):
        return basis_select467(d, rows.flatten(-2), use)[1].unflatten(
            -1, (2, w.size(2))
        )

    axis = basis_select467(d, g.flatten(-2), use)[0]
    row = pick(g)
    inv = project_wire467(-row, pick(lo), pick(hi))
    return u, w, axis, row, inv, use, err


def shared469(x, y, edge, core):
    # Compress on the ten visible groups instead of the 28 phase slots.
    u, _w_vis, d, g, inverse, use, err = compress467(x, read_phase469(y), edge, core)
    wire = (y * x.sum(2).unsqueeze(3)).sum(1).clamp_min(0.0)
    w = arena.norm(wire, 2)
    return u, w, d, g, inverse, use, err


def material_shared469(state, mode="use"):
    u, w, d, g = material467(state, mode)
    all_w = read_phase469(w)[:, :, phase.LABEL, :]
    scale = w / all_w.clamp_min(1.0e-100)
    return u, w, d, g[:, :, :, phase.LABEL] * scale.transpose(-2, -1)


def prior469(public, coef):
    import numpy as np
    from rtm_repair_memodaydory_maplehilltern import Filter

    cases = [Filter(r, coef, "memory", False, True) for r in public]
    weights = torch.from_numpy(np.stack([f.w for f in cases]))
    b = torch.from_numpy(np.stack([f.b for f in cases]))
    w, p = prior(public, coef)
    close(weights, w)
    close(read_phase469(b), p)
    return weights, b


def stages469(data, core, coef, init, when, style="phase", mode="use", size=20):
    # Preserve the distinct history of a wire in each archive correction branch.
    weights, p = init
    n = len(p)
    left = (
        p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    )
    right = arena.norm(p, 3)
    current = (left, right, p.new_zeros(n, 6, 9, 2), p.new_zeros(n, 6, 2, 2, 28))
    mass = weights.clone()
    trace = p.new_zeros(n, size, 4)
    hist = p.new_zeros(n, size, 6, 5)
    merged = (
        left[:, 0].clone(),
        right[:, 0].clone(),
        current[2][:, 0].clone(),
        current[3][:, 0].clone(),
    )
    tags = []

    def material(a, b, edge):
        if style == "phase":
            return material467(
                compress469(a, b, edge, core), "drop" if mode == "first" else mode
            )
        return material_shared469(
            shared469(a, b, edge, core), "drop" if mode == "first" else mode
        )

    for t in range(size):
        before = (when >= t).nonzero().flatten()
        after = (when < t).nonzero().flatten()
        if len(before):
            ids = before.repeat_interleave(6)
            sign, mask, table, obs = tick(data, ids, t)
            q = tuple(v[before].flatten(0, 1) for v in current)
            x, y, raw, z, rho, rates, edge = fact_phase469(q, obs, core, sign, coef)
            prop = normalize(mass[before] * z.view(-1, 6))
            mass[before] = prop
            ans = read466(raw, mask, table).view(-1, 6, 4)
            trace[before, t] = (prop[..., None] * ans).sum(1)
            hist[before, t] = torch.cat(
                (prop.reshape(-1, 1), z[:, None], rho[:, None], rates[:, :2]), 1
            ).unflatten(0, (-1, 6))
            done = when[before] == t
            if done.any():
                end = before[done]
                w = (
                    x.unflatten(0, (-1, 6))[done]
                    * prop[done, :, None, None, None, None]
                )
                r = y.unflatten(0, (-1, 6))[done]
                a, b = w.flatten(1, 2), r.flatten(1, 2)
                state = material(a, b, edge.view(-1, 6, 9, 2)[done, 0])
                for v, u in zip(merged, state, strict=True):
                    v[end] = u
            keep = (~done).repeat_interleave(6)
            if keep.any():
                if t == 0 and mode in ("use", "first"):
                    wx, wy = x[keep], y[keep]
                    u = (wx * wy.sum(3).unsqueeze(2)).sum(1)
                    w = arena.norm((wy * wx.sum(2).unsqueeze(3)).sum(1), 2)
                    state = lift468(u, w, edge[keep])
                else:
                    state = material(x[keep], y[keep], edge[keep])
                for v, u in zip(current, state, strict=True):
                    v[before[~done]] = u.unflatten(0, (-1, 6))
        if len(after):
            sign, mask, table, obs = tick(data, after, t)
            x, y, raw, z, rho, rates, edge = fact_phase469(
                tuple(v[after] for v in merged), obs, core, sign, coef
            )
            trace[after, t] = read466(raw, mask, table)
            hist[after, t, 0, 1:] = torch.cat(
                (z[:, None], rho[:, None], rates[:, :2]), 1
            )
            state = material(x, y, edge)
            for v, u in zip(merged, state, strict=True):
                v[after] = u
        tags.append(fingerprint(*current, *merged, trace[:, t], hist[:, t]))
    return trace, hist, tags, merged


def stages_reference469(
    data, core, coef, init, when, style="phase", mode="use", size=20
):
    weights, p = init
    n = len(weights)
    prior = p.new_tensor(arena.base.MASS)[None, None, :, None, None, None]
    states = prior * p.unsqueeze(2)
    mass = weights.clone()
    trace = p.new_zeros(n, size, 4)
    merged = states[:, 0].clone()

    def reduce(v, edge):
        if style == "full":
            return v
        if mode in ("drop", "first"):
            return v.sum(3, keepdim=True) * arena.norm(v.sum(1, keepdim=True), 3)
        x = torch.eye(9, dtype=v.dtype)[None, :, :, None, None].expand(
            len(v), 9, 9, 2, 2
        )
        if style == "phase":
            return expand467(material467(compress469(x, v, edge, core), mode))
        coarse = read_phase469(v)
        approx = expand467(material467(dense467(coarse, edge, core), mode))
        scale = v.sum(1) / coarse.sum(1)[:, :, phase.LABEL, :].clamp_min(1.0e-100)
        return approx[:, :, :, phase.LABEL, :] * scale[:, None]

    for t in range(size):
        for active in (True, False):
            group = ((when >= t) == active).nonzero().flatten()
            if not len(group):
                continue
            ids = group.repeat_interleave(6) if active else group
            sign, mask, table, obs = tick(data, ids, t)
            v = states[group].flatten(0, 1) if active else merged[group]
            moved, raw, z, _, _, edge = dense_phase469(v, obs, core, sign, coef)
            answers = read466(raw, mask, table)
            if not active:
                trace[group, t] = answers
                merged[group] = reduce(moved, edge)
                continue
            q = normalize(mass[group] * z.view(-1, 6))
            trace[group, t] = (q[:, :, None] * answers.view(-1, 6, 4)).sum(1)
            mass[group] = q
            done = when[group] == t
            if done.any():
                joined = (
                    q[done, :, None, None, None, None]
                    * moved.unflatten(0, (-1, 6))[done]
                ).sum(1)
                merged[group[done]] = reduce(joined, edge.view(-1, 6, 9, 2)[done, 0])
            keep = (~done).repeat_interleave(6)
            if keep.any():
                v = moved[keep]
                if t or mode not in ("use", "first"):
                    v = reduce(v, edge[keep])
                states[group[~done]] = v.unflatten(0, (-1, 6))
    return trace, merged


def causefree469(data, coef, init, when):
    # Each branch keeps sign, phase and bit. Use the learned common bit rate.
    mass, p = init
    mass = mass.clone()
    p = p.clone()
    trace = p.new_zeros(len(p), 20, 4)
    merged = p[:, 0].clone()
    for t in range(20):
        for active in (True, False):
            group = ((when >= t) == active).nonzero().flatten()
            if not len(group):
                continue
            ids = group.repeat_interleave(6) if active else group
            sign, mask, table, obs = tick(data, ids, t)
            b = p[group].flatten(0, 1) if active else merged[group]
            x = b * obs[:, :, phase.LABEL, :]
            z = x.sum((1, 2, 3))
            post = x / z[:, None, None, None]
            ans = read466(read_phase469(post), mask, table)
            u, v, r = rates469(b, post, sign, coef).T
            moved = advance_phase469(post, u, v)
            moved += (moved.flip(-1) - moved) * r[:, None, None, None]
            if active:
                q = normalize(mass[group] * z.view(-1, 6))
                mass[group] = q
                updated = moved.unflatten(0, (-1, 6))
                p[group] = updated
                trace[group, t] = (q[:, :, None] * ans.view(-1, 6, 4)).sum(1)
                done = when[group] == t
                merged[group[done]] = (
                    q[done, :, None, None, None] * updated[done]
                ).sum(1)
            else:
                trace[group, t] = ans
                merged[group] = moved
    return trace


def research469(data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    info = {"method": "phase"}

    def build(records, controls):
        init = prior469(records, coef)

        def start(style="phase", mode="use"):
            return stages469(data, core, coef, init, when, style, mode)

        path, hist, tags, state = start()
        external, dense = stages_reference469(data, core, coef, init, when)
        errors.append(close(path, external))
        errors.append(close(expand467(state), dense))
        if controls:
            info.update(
                prior=init[0].tolist(),
                init=init[1].tolist(),
                hist=hist.tolist(),
                tags=tags,
            )
            pred["stage"] = path
            pred["stage_check"] = external
            pred["phase112"] = causefree469(data, coef, init, when)
            pred["stage_full"] = stages_reference469(
                data, core, coef, init, when, "full"
            )[0]
            for key, style, mode in (
                ("wire", "wire", "use"),
                ("first", "phase", "first"),
                ("drop", "phase", "drop"),
                ("inverse", "phase", "inverse"),
            ):
                output, _, _, final = start(style, mode)
                check, last = stages_reference469(
                    data, core, coef, init, when, style, mode
                )
                errors.append(close(output, check))
                errors.append(close(expand467(final), last))
                pred["stage_" + key] = output
            for key, n in (
                ("always468", 1),
                ("phase112", 1),
                ("stage_drop", 2),
                ("stage_first", 3),
                ("stage_full", 3),
                ("stage_wire", 3),
            ):
                close(path[:, :n], pred[key][:, :n])
            for size in range(1, 21):
                clipped = arena.cut(data, index, size)
                out, signals, short, _ = stages469(
                    clipped, core, coef, init, when, size=size
                )
                assert short == tags[:size]
                assert torch.equal(path[:, :size], out) and torch.equal(
                    hist[:, :size], signals
                )
        return path, tags

    path, tags = build(public, True)

    def correct(records):
        clean = [flip(v[0], v[1]) for v in records]
        fixed, restored = build(clean, False)
        for source, previous, expected in (
            (public, path, tags),
            (clean, fixed, restored),
        ):
            again, actual = build(source, False)
            assert expected == actual and torch.equal(previous, again)
        info.update(restored=restored)
        return fixed

    return info, correct


@torch.no_grad()
def study(seeds, scheme=None, method="hedge"):
    policy = old.Policy()
    scheme = scheme or "two_bit"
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
    early, restore = research468(method, data, core, public, calls, coef, pred, errors)
    stage, repair_stage = research469(data, core, public, calls, coef, pred, errors)
    for value in pred.values():
        rank(value)
    trust = x[..., 10].tolist()
    details, states = action(records)
    pred["repair_updated"] = repair(records)
    rank(pred["repair_updated"])
    pred["repair_triplet"] = correct(records)
    rank(pred["repair_triplet"])
    pred["repair_early"] = restore(records)
    rank(pred["repair_early"])
    pred["repair_stage"] = repair_stage(records)
    rank(pred["repair_stage"])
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
        stage=stage,
        early=early,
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
