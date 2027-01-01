"""Preserve both bit-conditioned cause and wiring vectors for the next observation."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import rtm_repair_memodaydory_willowbridgeswift as guard
import torch
from rtm_repair_memodaydory_cedarvalekite import (
    basis_select467,
    choices467,
    directions467,
    project_wire467,
    reference467,
)
from rtm_repair_memodaydory_firhavenlark import split_sources
from rtm_repair_memodaydory_goldbirchrail import (
    edges466,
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
from rtm_repair_memodaydory_willowbridgeswift import contrast467

SEEDS = range(430501001, 430501009)


def separate467(x, y, u, w, f):
    a = torch.einsum("brcsi,bcsj->brsji", x, f)
    a = torch.einsum("brsji,brski->bsjik", a, y)
    prod = torch.einsum("bcsi,bcsj->bsji", u, f).unsqueeze(-1) * w.transpose(
        -2, -1
    ).unsqueeze(2)
    return a - prod


def separate_bounds467(u, w, d):
    ratio = u.unsqueeze(3) / d.abs().clamp_min(1.0e-100).unsqueeze(-1)
    a, b = [
        torch.where((d * j > 0).unsqueeze(-1), ratio, torch.inf).amin(1)
        for j in (1.0, -1.0)
    ]
    valid = (d.amax(1) > 0) & (d.amin(1) < 0)
    a, b = [torch.where(valid[..., None], q, 0.0) for q in (a, b)]
    scale = w.transpose(-2, -1).unsqueeze(2)
    return -a.unsqueeze(-1) * scale, b.unsqueeze(-1) * scale


def compress467(x, y, edge, core, key="two_bit"):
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
        return basis_select467(d, rows.flatten(-2), use)[1].unflatten(-1, (2, 10))

    axis = basis_select467(d, g.flatten(-2), use)[0]
    row = pick(g)
    inv = project_wire467(-row, pick(lo), pick(hi))
    return u, w, axis, row, inv, use, err


def material467(state, kind="use"):
    u, w, d, g, negative = state[:5]
    if kind == "inverse":
        g = negative
    if kind == "drop":
        g = g * 0
    return u, w, d, g


def expand467(state):
    u, w, d, g = state
    return u.unsqueeze(3) * w.unsqueeze(1) + d[:, :, :, None, None] * g.transpose(
        -2, -1
    ).unsqueeze(1)


def filtered467(state, obs, core, reference_rho=None):
    u, w, d, g = state
    # Two signed factors per old bit, with global normalization.
    x = torch.stack([u, d[..., None].expand_as(u)], 1)
    y = torch.stack([w, g.transpose(-2, -1)], 1)
    weighted = w * obs
    mass = weighted * u.sum(1)[:, :, None, :]
    z = mass.sum((1, 2, 3))
    assert z.amin() > 0
    raw = mass / z[:, None, None, None]
    y = y * obs[:, None] / z[:, None, None, None, None]
    now = (x * y.sum(3).unsqueeze(2)).sum((1, 3, 4))
    old = u.sum((2, 3))
    feat = torch.stack(
        (torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)),
        1,
    )
    rho = (
        0.5
        * u.new_tensor(core[2]).sigmoid()
        * (feat @ u.new_tensor(core[3:])).sigmoid()
    )
    if reference_rho is not None:
        rho = reference_rho
    pi = u.new_tensor(arena.base.MASS)[None, None, :, None, None]
    x = x + rho[:, None, None, None, None] * (pi * x.sum(2, keepdim=True) - x)
    return x, y, raw, z, rho


def dense467(joint, edge, core, key="two_bit"):
    # Recompute directly from the full joint by representing each cause as a component.
    x = torch.eye(9, dtype=joint.dtype, device=joint.device)[
        None, :, :, None, None
    ].expand(len(joint), 9, 9, 2, 2)
    return compress467(x, joint, edge, core, key)


def switch467(x, y, edge, core, key="two_bit"):
    wires = 0.9 * y + 0.05 * (y[:, :, :, N0, :] + y[:, :, :, N1, :])
    on = x * edge[:, None, :, :, None]
    return compress467(
        torch.cat([x - on, on.flip(-1)], 1),
        torch.cat([wires, wires.flip(-1)], 1),
        edge,
        core,
        key,
    )


def initial467(data, core, init, when, key="two_bit"):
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


def trace467(n, like, size):
    return {
        k: like.new_zeros(n, size, *shape)
        for k, shape in (
            ("d", (9, 2)),
            ("g", (2, 2, 10)),
            ("use", (2,)),
            ("err", (2, 7)),
            ("rho", ()),
            ("z", ()),
        )
    }


def material_mode467(info, mode, age):
    u, w, d, g = material467(info, mode)
    if mode == "first":
        g = g * (age == 1)[:, None, None, None]
    if mode == "later":
        g = g * (age > 1)[:, None, None, None]
    return u, w, d, g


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
    key="two_bit",
):
    info = tuple(v.clone() for v in initial)
    result = prefix[:, :size].clone()
    n = len(when)
    logs = trace467(n, prefix, size)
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
            joint = expand467(material)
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
            x, y, raw, z, rho = filtered467(
                material, obs, core, None if force is None else force[ids, t]
            )
            packed = switch467(x, y, edge, core, key)
            ans = read466(raw, mask, table)
        if mode == "drop" and force is None:
            local[ids[when[ids] == t - 1], t] = ans[when[ids] == t - 1]
            if t + 1 < size:
                untreated = material_mode467(before, "use", t - when[ids])
                a, b, *_ = filtered467(untreated, obs, core)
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
                "robust",
            ):
                variant = guard.initial467(data, core, init, when, key)[1]
                pred[key] = guard.forward467(
                    core, data, when, prefix, variant, key=key
                )[0]
            for key in ("restore_b", "common_b"):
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
