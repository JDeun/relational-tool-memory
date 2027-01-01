"""Route the internal transition by the evidence for two shared-state forecasts."""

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
    expand467,
    filtered467,
    material467,
    research467,
)
from rtm_repair_memodaydory_northpinequail import fold_path469
from rtm_repair_memodaydory_orchardcloudauk import (
    advance_phase469,
    causefree469,
    compress469,
    prior469,
    rates469,
    read_phase469,
    stages469,
    stages_reference469,
)

SEEDS = range(434501001, 434501009)


def law469(v, how):
    if how in ("track", "lossless"):
        return v
    if how == "opposed":
        return 1.0 - v
    return torch.full_like(v, {"half": 0.5, "flat": 0.0, "cause": 1.0}[how])


def factors469(state, obs, core, sign, coef, g):
    left, w, _, _ = state
    x, y, raw, z, rho = filtered467(state, obs[:, :, phase.LABEL, :], core)
    rates = rates469(left.sum(1).unsqueeze(2) * w, raw, sign, coef)
    h = advance_phase469(y, rates[:, 0], rates[:, 1])
    f = edges466(left, core, sign)
    change = f - rates[:, 2, None, None]
    edge = rates[:, 2, None, None] + g[:, None, None] * change
    # bit-zero probability difference of the two next visible forecasts
    amount = (x * change[:, None, :, :, None]).sum(2)
    delta = read_phase469((h * amount.unsqueeze(3)).sum(1))
    shift = delta[..., 1] - delta[..., 0]
    swap = x * edge[:, None, :, :, None]
    a, b = torch.cat((x - swap, swap.flip(-1)), 1), torch.cat((h, h.flip(-1)), 1)
    return a, b, read_phase469(raw), z, rho, rates, f, shift


def initial469(x, y, edge, g):
    # Before the initial bit transition cause is independent. Compute the
    # signed difference before the flip to cover mean flip probability 1/2.
    u = (x * y.sum(3).unsqueeze(2)).sum(1)
    w = arena.norm((y * x.sum(2).unsqueeze(3)).sum(1), 2)
    a, b = x.chunk(2, 1)
    pre = (y.chunk(2, 1)[0] * (a + b.flip(-1)).sum(2).unsqueeze(3)).sum(1)
    diff = (pre.flip(-1) - pre).transpose(-2, -1)
    pi = x.new_tensor(arena.base.MASS)[None, :, None]
    d = pi * (edge - (pi * edge).sum(1, keepdim=True)) * g[:, None, None]
    shift = diff - w.transpose(-2, -1) * diff.sum(-1, keepdim=True)
    return u, w, d, shift


def evidence469(mass, current, merged, after, obs, prior_g, delta):
    def read(state):
        u, w, *_ = state
        return read_phase469(u.sum(-3).unsqueeze(-2) * w)

    prediction = (read(current) * mass[:, :, None, None, None]).sum(1)
    prediction[after] = read(merged)[after]
    z = (prediction * obs).sum((1, 2, 3))
    gap = ((obs[..., 0] - obs[..., 1]) * delta).sum((1, 2))
    p = z - prior_g * gap
    q = z + (1 - prior_g) * gap
    assert min(float(p.min()), float(q.min())) > 0.0
    return p, q, z


def track469(data, core, coef, init, when, how="track", mode="use", size=20):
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
        return material467(compress469(a, b, edge, core), mode)

    odds = p.new_zeros(n)
    delta = p.new_zeros(n, 2, 10)
    g = law469(odds.sigmoid(), how)
    ledger = p.new_zeros(n, size, 4)
    for t in range(size):
        before = (when >= t).nonzero().flatten()
        after = (when < t).nonzero().flatten()
        lo, hi, total = evidence469(
            mass, current, merged, after, data[3][:, t], g, delta
        )
        odds = odds + (hi.log() - lo.log())
        g = law469(odds.sigmoid(), how)
        ledger[:, t] = torch.stack((lo, hi, total, g), 1)
        if len(before):
            ids = before.repeat_interleave(6)
            sign, mask, table, obs = tick(data, ids, t)
            q = tuple(v[before].flatten(0, 1) for v in current)
            x, y, raw, z, rho, rates, edge, diff = factors469(
                q, obs, core, sign, coef, g[ids]
            )
            prop = normalize(mass[before] * z.view(-1, 6))
            delta[before] = (diff.unflatten(0, (-1, 6)) * prop[:, :, None, None]).sum(1)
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
                if t == 0 and mode == "use":
                    state = initial469(x[keep], y[keep], edge[keep], g[ids[keep]])
                else:
                    state = material(x[keep], y[keep], edge[keep])
                for v, u in zip(current, state, strict=True):
                    v[before[~done]] = u.unflatten(0, (-1, 6))
        if len(after):
            sign, mask, table, obs = tick(data, after, t)
            x, y, raw, z, rho, rates, edge, diff = factors469(
                tuple(v[after] for v in merged), obs, core, sign, coef, g[after]
            )
            delta[after] = diff
            trace[after, t] = read466(raw, mask, table)
            hist[after, t, 0, 1:] = torch.cat(
                (z[:, None], rho[:, None], rates[:, :2]), 1
            )
            state = material(x, y, edge)
            for v, u in zip(merged, state, strict=True):
                v[after] = u
        tags.append(
            fingerprint(
                *current, *merged, delta, odds, ledger[:, t], trace[:, t], hist[:, t]
            )
        )
    return trace, hist, tags, merged, ledger


def fork469(joint, obs, core, sign, coef):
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
    branches = []
    for rate in (rates[:, 2, None, None], edge):
        part = moved * rate[:, :, :, None, None]
        branches.append(moved - part + part.flip(-1))
    return torch.stack(branches, 1), read_phase469(raw), z, edge


def track_reference469(data, core, coef, init, when, how="track", mode="use", size=20):
    weights, p = init
    n = len(weights)
    prior = p.new_tensor(arena.base.MASS)[None, None, :, None, None, None]
    states = prior * p.unsqueeze(2)
    mass = weights.clone()
    trace = p.new_zeros(n, size, 4)
    merged = states[:, 0].clone()
    ledger = p.new_zeros(n, size, 4)
    pair = p.new_zeros(n, 2, 2, 10, 2)
    level = p.new_ones(n, 2) * 0.5

    def reduce(v, edge):
        if how == "lossless":
            return v
        if mode == "drop":
            return v.sum(3, keepdim=True) * arena.norm(v.sum(1, keepdim=True), 3)
        x = torch.eye(9, dtype=v.dtype)[None, :, :, None, None].expand(
            len(v), 9, 9, 2, 2
        )
        return expand467(material467(compress469(x, v, edge, core), mode))

    g = level[:, 1]
    for t in range(size):
        if t == 0:
            raw = read_phase469((mass[:, :, None, None, None] * p).sum(1))
            pair[:] = raw[:, None]
        zpair = (pair * data[3][:, t, None]).sum((2, 3, 4))
        if t:
            total = (1.0 - g) * zpair[:, 0] + g * zpair[:, 1]
        else:
            total = zpair[:, 0]
        level = normalize(level * zpair)
        g = law469(level[:, 1], how)
        ledger[:, t] = torch.cat((zpair, total[:, None], g[:, None]), 1)
        for active in (True, False):
            group = ((when >= t) == active).nonzero().flatten()
            if not len(group):
                continue
            ids = group.repeat_interleave(6) if active else group
            sign, mask, table, obs = tick(data, ids, t)
            v = states[group].flatten(0, 1) if active else merged[group]
            both, raw, z, edge = fork469(v, obs, core, sign, coef)
            moved = (
                both[:, 0] + (both[:, 1] - both[:, 0]) * g[ids, None, None, None, None]
            )
            next_visible = read_phase469(both.sum(2))
            answers = read466(raw, mask, table)
            if not active:
                pair[group] = next_visible
                trace[group, t] = answers
                merged[group] = reduce(moved, edge)
                continue
            q = normalize(mass[group] * z.view(-1, 6))
            trace[group, t] = (q[:, :, None] * answers.view(-1, 6, 4)).sum(1)
            pair[group] = (
                q[:, :, None, None, None, None] * next_visible.unflatten(0, (-1, 6))
            ).sum(1)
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
    return trace, merged, ledger


def research469(data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    info = {"method": "track"}

    def build(records, controls):
        init = prior469(records, coef)

        def start(style="phase", mode="use"):
            return stages469(data, core, coef, init, when, style, mode)

        path, hist, tags, state, ledger = track469(data, core, coef, init, when)
        external, dense, observed = track_reference469(data, core, coef, init, when)
        errors.append(close(ledger, observed))
        errors.append(close(path, external))
        errors.append(close(expand467(state), dense))
        if controls:
            info.update(
                ledger=ledger.tolist(),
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
            for mode in ("use", "first", "drop", "inverse"):
                name = "fold469" if mode == "use" else "fold_" + mode + "469"
                pred[name] = fold_path469(data, core, coef, init, when, mode)[0]
            edges = []
            for how, key in (("flat", "phase112"), ("cause", "phase_a469")):
                alt = track469(data, core, coef, init, when, how)
                errors.append(close(alt[0], pred[key]))
                edges.append(alt[4][:, :, 2])
            weight = torch.stack(edges, -1).log().cumsum(1).softmax(-1)
            info["expert"] = weight.tolist()
            pred["answer_mean469"] = (pred["phase112"] + pred["phase_a469"]) * 0.5
            pred["answer_odds469"] = (
                weight[:, :, :1] * pred["phase112"]
                + weight[:, :, 1:] * pred["phase_a469"]
            )
            for how, mode, name in (
                ("half", "use", "static469"),
                ("opposed", "use", "anti469"),
                ("track", "drop", "remove469"),
                ("track", "inverse", "reflect469"),
            ):
                other = track469(data, core, coef, init, when, how, mode)
                trial, last, log = track_reference469(
                    data, core, coef, init, when, how, mode
                )
                errors.extend(
                    (
                        close(other[0], trial),
                        close(other[4], log),
                        close(expand467(other[3]), last),
                    )
                )
                pred[name] = other[0]
            pred["adaptive_full469"] = track_reference469(
                data, core, coef, init, when, "lossless"
            )[0]
            for key, n in (
                ("always468", 1),
                ("phase112", 1),
                ("remove469", 2),
                ("static469", 2),
                ("adaptive_full469", 3),
            ):
                close(path[:, :n], pred[key][:, :n])
            for size in range(1, 21):
                clipped = arena.cut(data, index, size)
                out, signals, short, _, record = track469(
                    clipped, core, coef, init, when, size=size
                )
                assert short == tags[:size] and torch.equal(ledger[:, :size], record)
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
