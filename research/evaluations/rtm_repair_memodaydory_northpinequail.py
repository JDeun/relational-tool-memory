"""Share a phase vector per visible wire while retaining the cause association."""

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
    rank,
    revise,
    targets,
    tick,
    train,
    training,
)
from rtm_repair_memodaydory_northorchardwren import (
    compress467,
    dense467,
    expand467,
    filtered467,
    material467,
    research467,
)
from rtm_repair_memodaydory_orchardcloudauk import (
    advance_phase469,
    causefree469,
    dense_phase469,
    fact_phase469,
    prior469,
    read_phase469,
    stages469,
    stages_reference469,
)
from rtm_repair_memodaydory_stonearchvireo import lift468

SEEDS = range(434301001, 434301009)


def concentration469(joint):
    # q is shared across causes, signs and bits at fixed observed wire.
    mass = joint.sum((1, 2, 4))
    visible = read_phase469(mass[..., None]).squeeze(-1)
    return mass / visible[:, phase.LABEL].clamp_min(1.0e-100)


def unpack_folded469(state):
    u, w, d, g, a = state
    wire = expand467((u, w, d, g))
    return wire[:, :, :, phase.LABEL, :] * a[:, None, None, :, None]


def compact_shift469(y, a, u, v):
    # Avoid expanding two 28-column factors once a(q|wire) is shared.
    shape = (len(y), 1, 1, 9, 1)
    out = y.clone()
    start = y[:, :, :, phase.ACTIVE, :] * (u[:, None] * a[:, :9]).view(shape)
    once = y[:, :, :, phase.FIRST, :] * (v[:, None] * a[:, 9:18]).view(shape)
    out[:, :, :, phase.ACTIVE, :] += 0.5 * once - start
    out[:, :, :, phase.FIRST, :] += start - once
    out[:, :, :, phase.SECOND, :] += 0.5 * once
    return out


def folded_step469(state, obs, core, sign, coef):
    u, w, d, g, a = state
    x, y, raw, z, rho = filtered467((u, w, d, g), obs, core)
    old = (u.sum(1).unsqueeze(2) * w).sum((1, 3))
    new = raw.sum((1, 3))
    feat = torch.stack(
        (
            torch.ones_like(z),
            new.square().sum(1),
            (old - new).abs().sum(1),
            sign[:, 0] * sign[:, 1],
        ),
        1,
    )
    rates = (feat @ coef + z.new_tensor(phase.m.LOGIT)).sigmoid()
    h, k = rates[:, :2].T
    moved = compact_shift469(y, a, h, k)
    reduced = advance_phase469((a * new[:, phase.LABEL])[..., None], h, k)
    ratio = reduced.squeeze(-1) / read_phase469(reduced).squeeze(-1)[
        :, phase.LABEL
    ].clamp_min(1.0e-100)
    edge = edges466(u, core, sign)
    swap = x * edge[:, None, :, :, None]
    return (
        torch.cat((x - swap, swap.flip(-1)), 1),
        torch.cat((moved, moved.flip(-1)), 1),
        raw,
        z,
        rho,
        rates,
        edge,
        ratio,
        reduced.squeeze(-1),
    )


def fold_path469(data, core, coef, init, when, mode="use", size=20):
    weights, p = init
    n = len(p)
    assert int(when.min()) >= 2
    left = (
        p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    )
    right = arena.norm(p, 3)
    mass = weights.clone()
    trace = p.new_zeros(n, size, 4)
    hist = p.new_zeros(n, size, 6, 5)
    tags = []
    current = merged = ()

    def material(x, y, edge, ratio):
        state = material467(
            compress467(x, y, edge, core), "drop" if mode == "first" else mode
        )
        return (*state, ratio)

    for t in range(size):
        before = (when >= t).nonzero().flatten()
        after = (when < t).nonzero().flatten()
        if len(before):
            ids = before.repeat_interleave(6)
            sign, mask, table, obs = tick(data, ids, t)
            if t == 0:
                q = (
                    left.flatten(0, 1),
                    right.flatten(0, 1),
                    p.new_zeros(n * 6, 9, 2),
                    p.new_zeros(n * 6, 2, 2, 28),
                )
                x, steps, raw, z, rho, rates, edge = fact_phase469(
                    q, obs, core, sign, coef
                )
                y = read_phase469(steps)
                phase_mass = (steps * x.sum(2).unsqueeze(3)).sum((1, 2, 4))
                ratio = divide469(phase_mass)
            else:
                q = tuple(v[before].flatten(0, 1) for v in current)
                x, y, raw, z, rho, rates, edge, ratio, phase_mass = folded_step469(
                    q, obs, core, sign, coef
                )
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
                joint_mass = (
                    phase_mass.view(-1, 6, 28)[done] * prop[done, :, None]
                ).sum(1)
                state = material(
                    a, b, edge.view(-1, 6, 9, 2)[done, 0], divide469(joint_mass)
                )
                for v, u in zip(merged, state, strict=True):
                    v[end] = u
            keep = (~done).repeat_interleave(6)
            if keep.any():
                if t == 0 and mode in ("use", "first"):
                    u = (x * y.sum(3).unsqueeze(2)).sum(1)
                    w = arena.norm((y * x.sum(2).unsqueeze(3)).sum(1), 2)
                    state = (*lift468(u, w, edge), ratio)
                else:
                    state = material(x[keep], y[keep], edge[keep], ratio[keep])
                if t == 0:
                    current = tuple(u.unflatten(0, (-1, 6)).clone() for u in state)
                    merged = tuple(v[:, 0].clone() for v in current)
                else:
                    for v, u in zip(current, state, strict=True):
                        v[before[~done]] = u.unflatten(0, (-1, 6))
        if len(after):
            sign, mask, table, obs = tick(data, after, t)
            x, y, raw, z, rho, rates, edge, ratio, _ = folded_step469(
                tuple(v[after] for v in merged), obs, core, sign, coef
            )
            trace[after, t] = read466(raw, mask, table)
            hist[after, t, 0, 1:] = torch.cat(
                (z[:, None], rho[:, None], rates[:, :2]), 1
            )
            state = material(x, y, edge, ratio)
            for v, u in zip(merged, state, strict=True):
                v[after] = u
        tags.append(fingerprint(*current, *merged, trace[:, t], hist[:, t]))
    return trace, hist, tags, merged


def divide469(m):
    return m / read_phase469(m[..., None]).squeeze(-1)[:, phase.LABEL].clamp_min(
        1.0e-100
    )


def joint_fold469(data, core, coef, init, when, mode="use", size=20):
    weights, p = init
    n = len(weights)
    prior = p.new_tensor(arena.base.MASS)[None, None, :, None, None, None]
    states = prior * p.unsqueeze(2)
    mass = weights.clone()
    trace = p.new_zeros(n, size, 4)
    merged = states[:, 0].clone()
    initial_tv = None

    def reduce(v, edge, first=False):
        # Explicit projection on the visible joint, then redistribute each
        # projected cell by the pooled phase posterior of its wire.
        coarse = read_phase469(v)
        if first and mode in ("use", "first"):
            approx = coarse
        elif mode in ("drop", "first"):
            approx = coarse.sum(3, keepdim=True) * arena.norm(
                coarse.sum(1, keepdim=True), 3
            )
        else:
            approx = expand467(material467(dense467(coarse, edge, core), mode))
        return (
            approx[:, :, :, phase.LABEL, :]
            * concentration469(v)[:, None, None, :, None]
        )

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
                reduced = reduce(v, edge[keep], t == 0)
                if t == 0:
                    initial_tv = 0.5 * (v - reduced).abs().flatten(1).sum(1).view(n, 6)
                v = reduced
                states[group[~done]] = v.unflatten(0, (-1, 6))
    return trace, merged, initial_tv


def research469(data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    info = {"method": "fold"}

    def build(records, controls):
        init = prior469(records, coef)

        def start(style="phase", mode="use"):
            return stages469(data, core, coef, init, when, style, mode)

        path, hist, tags, state = fold_path469(data, core, coef, init, when)
        external, dense, initial_tv = joint_fold469(data, core, coef, init, when)
        errors.append(close(path, external))
        errors.append(close(unpack_folded469(state), dense))
        if controls:
            info.update(
                initial_tv=initial_tv.tolist(),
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
            pred["phase_a469"] = start()[0]
            for mode in ("first", "drop", "inverse"):
                val, _, _, state = fold_path469(data, core, coef, init, when, mode)
                out, other, _ = joint_fold469(data, core, coef, init, when, mode)
                errors.extend((close(val, out), close(unpack_folded469(state), other)))
                pred["fold_" + mode + "469"] = val
            for key, n in (
                ("always468", 1),
                ("phase112", 1),
                ("stage_drop", 2),
                ("stage_first", 2),
                ("stage_full", 2),
                ("stage_wire", 2),
                ("phase_a469", 2),
                ("fold_drop469", 2),
                ("fold_first469", 3),
            ):
                close(path[:, :n], pred[key][:, :n])
            for size in range(1, 21):
                clipped = arena.cut(data, index, size)
                out, signals, short, _ = fold_path469(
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
