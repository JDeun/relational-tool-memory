"""Allocate trust by the competing archive explanations at the intervention."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_amberbrooklark import research468
from rtm_repair_memodaydory_fieldcedarauk import (
    persistence470,
    switch_ref470,
)
from rtm_repair_memodaydory_goldbirchrail import read466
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
from rtm_repair_memodaydory_maplewindhawk import (
    fork469,
    research469,
)
from rtm_repair_memodaydory_northorchardwren import (
    expand467,
    material467,
    research467,
)
from rtm_repair_memodaydory_oakmeadowrail import (
    blind470,
    compare_small470,
)
from rtm_repair_memodaydory_oakmeadowrail import (
    small_path470 as original470,
)
from rtm_repair_memodaydory_orchardcloudauk import (
    compress469,
    prior469,
)

SEEDS = range(436501001, 436501009)


def assign470(prior, route):
    assert prior.size(1) == 12
    clean = prior[:, :2].sum(1)
    base = prior.new_full((len(prior), 6), 0.05)
    base[:, 0] = 0.95
    if route == "sorted":
        return base
    if route == "reverse":
        return 1.0 - base
    if route == "flat":
        return torch.full_like(base, 0.5)
    assert route == "pooled"
    return (0.05 + 0.9 * clean[:, None]).expand_as(base)


def compress_sleep470(
    prior, x, y, rest, pre, edge, stay, core, first=False, mode="use", route="sorted"
):
    # Prior refers to current posterior weights of the source branches.
    n, m = prior.shape
    p = stay.view(n, 1)
    kernel = torch.stack((p, 1 - p, 1 - p, p), -1).reshape(n, 2, 2)
    if m == 12:
        to = assign470(prior, route)
        assignment = torch.stack((1.0 - to, to), 2).unsqueeze(2)
    else:
        assignment = kernel[:, None]
    raw = prior.reshape(n, m // 2, 2, 1) * assignment
    weights = raw.sum((1, 2))
    a = (raw / weights[:, None, None, :]).reshape(-1, 2, 2)
    count = m // 2

    def average(state):
        return state.reshape(n, count, *state.shape[1:]).sum(1)

    valid = (y * x.sum(2).unsqueeze(3)).sum(1)
    asleep = average(
        rest * a[:, 0, 0, None, None, None] + valid * a[:, 1, 0, None, None, None]
    )
    pi = x.new_tensor(arena.base.MASS)[None, :, None]
    if first and mode == "use":
        assert m == 2
        # Both branches start at the same independent law. No division
        # by 1-2*mean_flip, even when the induced flip probability is 1/2.
        gain = a[:, 1, 1]
        b = valid * gain[:, None, None, None] + rest * a[:, 0, 1, None, None, None]
        diff = (pre.flip(-1) - pre).transpose(-2, -1)
        d = pi * (edge - (pi * edge).sum(1, keepdim=True)) * gain[:, None, None]
        u = pi[..., None] * b.sum(2)[:, None] + d[..., None] * diff.sum(3)[:, None]
        w = arena.norm(b, 2)
        g = diff - w.transpose(-2, -1) * diff.sum(3, keepdim=True)
        result = u, w, d, g
    else:
        # The new trust stream receives the trusted factor pairs and a
        # rank-one contribution from each formerly ignored hypothesis.
        reset = pi[:, None, :, :, None] * a[:, 0, 1, None, None, None, None]
        alive = x * a[:, 1, 1, None, None, None, None]
        left = torch.cat((reset.expand(-1, 1, 9, 2, 2), alive), 1)
        right = torch.cat((rest[:, None], y), 1)
        left = left.unflatten(0, (n, count)).flatten(1, 2)
        right = right.unflatten(0, (n, count)).flatten(1, 2)
        f = edge.unflatten(0, (n, count))[:, 0]
        result = material467(compress469(left, right, f, core), mode)
    return weights, (asleep, *result)


def assigned_path470(
    data, core, coef, init, when, persist=0.95, mode="use", size=20, route="sorted"
):
    # A row is moved from the six archive hypotheses into the merged stream
    # only after the single real intervention has been incorporated.
    weights, p = init
    n = len(p)
    u = p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    w = arena.norm(p, 3)
    live = (p.clone(), u, w, p.new_zeros(n, 6, 9, 2), p.new_zeros(n, 6, 2, 2, 28))
    tail = tuple(v[:, :1].clone() for v in live)
    mass = weights.repeat_interleave(2, 1) * 0.5
    joined = p.new_full((n, 2), 0.5)
    trace = p.new_zeros(n, size, 4)
    ledger = p.new_zeros(n, size, 12, 2)
    tags = []
    for t in range(size):
        for active in (True, False):
            group = ((when >= t) == active).nonzero().flatten()
            if not len(group):
                continue
            width = 12 if active else 2
            prior = (mass if active else joined)[group]
            cur = tuple(v[group].flatten(0, 1) for v in (live if active else tail))
            ids = group.repeat_interleave(width // 2)
            sign, mask, table, obs = tick(data, ids, t)
            x, y, rest, pre, raw, z, edge = blind470(cur, obs, core, sign, coef)
            answer = read466(
                raw.flatten(0, 1),
                mask.repeat_interleave(2, 0),
                table.repeat_interleave(2, 0),
            )
            post = normalize(prior * z.view(-1, width))
            ledger[group, t, :width] = torch.stack((post, z.view(-1, width)), 2)
            trace[group, t] = (post[:, :, None] * answer.view(-1, width, 4)).sum(1)
            for keep in (True, False) if active else (False,):
                take = (when[group] > t) == keep
                if not take.any():
                    continue
                rows = group[take]
                ix = take.repeat_interleave(width // 2)
                count = 12 if keep else 2
                next_q = post[take].reshape(len(rows) * count // 2, -1)
                gain = next_q.sum(1, keepdim=True)
                rate = p.new_full((len(next_q),), persist)
                weight, buf = compress_sleep470(
                    next_q / gain,
                    x[ix],
                    y[ix],
                    rest[ix],
                    pre[ix],
                    edge[ix],
                    rate,
                    core,
                    t == 0,
                    mode,
                    route,
                )
                dest = mass if keep else joined
                dest[rows] = (weight * gain).view(-1, count)
                for out, v in zip(live if keep else tail, buf, strict=True):
                    out[rows] = v.unflatten(0, (-1, count // 2))
        tags.append(fingerprint(*live, *tail, mass, joined, trace[:, t], ledger[:, t]))
    return trace, ledger, tags, tail, joined


def reference_flow470(pair, joint, edge, persistence, core, first, full, mode, route):
    n, m = pair.shape
    if m == 2:
        return switch_ref470(pair, joint, edge, persistence, core, first, full, mode)
    assert m == 12 and not first
    # Add each archive hypothesis separately, using posterior trust mass
    # before normalizing either destination.
    desired = pair.new_full((n,), 0.05) + 0.9 * pair[:, :2].sum(1)
    j = joint.unflatten(0, (n, m))
    pi = joint.new_tensor(arena.base.MASS)[None, :, None, None, None]
    left = torch.zeros_like(j[:, 0])
    right = left.clone()
    for hypothesis in range(6):
        rule = 0.95 if not hypothesis else 0.05
        if route == "reverse":
            rule = 1.0 - rule
        if route == "flat":
            rule = 0.5
        if route == "pooled":
            rule = desired[:, None, None, None, None]
        for h in (0, 1):
            k = 2 * hypothesis + h
            z = pair[:, k, None, None, None, None] * j[:, k]
            left += z * (1.0 - rule)
            if mode == "erase" and not h:
                z = pi * z.sum(1, keepdim=True)
            right += z * rule
    mixed = torch.stack((left, right), 1)
    mass = mixed.flatten(2).sum(2)
    if route in ("sorted", "pooled"):
        close(mass[:, 1], desired)
    value = (mixed / mass[:, :, None, None, None, None]).flatten(0, 1)
    if full:
        return mass, value
    f = edge.reshape(n, m, 9, 2)[:, :2].flatten(0, 1)
    x = torch.eye(9, dtype=joint.dtype)[None, :, :, None, None].expand(
        2 * n, 9, 9, 2, 2
    )
    return mass, expand467(material467(compress469(x, value, f, core), "use"))


def reference_path470(
    data,
    core,
    coef,
    init,
    when,
    persist=0.95,
    mode="erase",
    full=False,
    size=20,
    route="sorted",
):
    # A row is moved from the six archive hypotheses into the merged stream
    # only after the single real intervention has been incorporated.
    weights, p = init
    n = len(p)
    u = p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    w = arena.norm(p, 3)
    initial = (u, w, p.new_zeros(n, 6, 9, 2), p.new_zeros(n, 6, 2, 2, 28))
    state = tuple(v.flatten(0, 1).repeat_interleave(2, 0) for v in initial)
    state = (expand467(state),)
    live = tuple(v.unflatten(0, (n, 12)) for v in state)
    tail = tuple(v[:, :2].clone() for v in live)
    mass = weights.repeat_interleave(2, 1) * 0.5
    joined = p.new_full((n, 2), 0.5)
    trace = p.new_zeros(n, size, 4)
    ledger = p.new_zeros(n, size, 12, 2)
    tags = []
    for t in range(size):
        for active in (True, False):
            group = ((when >= t) == active).nonzero().flatten()
            if not len(group):
                continue
            width = 12 if active else 2
            prior = (mass if active else joined)[group]
            cur = tuple(v[group].flatten(0, 1) for v in (live if active else tail))
            ids = group.repeat_interleave(width)
            sign, mask, table, obs = tick(data, ids, t)
            choice = torch.arange(len(ids)) % 2
            both, raw, z, edge = fork469(cur[0], obs, core, sign, coef)
            joint = both[torch.arange(len(ids)), choice]
            answer = read466(raw, mask, table)
            post = normalize(prior * z.view(-1, width))
            ledger[group, t, :width] = torch.stack((post, z.view(-1, width)), 2)
            trace[group, t] = (post[:, :, None] * answer.view(-1, width, 4)).sum(1)
            for keep in (True, False) if active else (False,):
                take = (when[group] > t) == keep
                if not take.any():
                    continue
                rows = group[take]
                ix = take.repeat_interleave(width)
                count = 12 if keep else 2
                next_q = post[take].reshape(len(rows) * count // 2, -1)
                gain = next_q.sum(1, keepdim=True)
                rate = p.new_full((len(next_q),), persist)
                weight, v = reference_flow470(
                    next_q / gain,
                    joint[ix],
                    edge[ix],
                    rate,
                    core,
                    t == 0,
                    full,
                    mode,
                    route,
                )
                buf = (v,)
                dest = mass if keep else joined
                dest[rows] = (weight * gain).view(-1, count)
                for out, v in zip(live if keep else tail, buf, strict=True):
                    out[rows] = v.unflatten(0, (-1, count))
        tags.append(fingerprint(*live, *tail, mass, joined, trace[:, t], ledger[:, t]))
    return trace, ledger, tags, tail, joined


def research470(data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    info = {"method": "assign"}

    def build(records, controls):
        init = prior469(records, coef)

        def run(persist=0.75, mode="use", direct=False, full=False):
            return persistence470(
                data, core, coef, init, when, persist, mode, direct, full
            )

        def small(persist=0.95, mode="use"):
            return original470(data, core, coef, init, when, persist, mode)

        def dest(route="sorted", mode="use"):
            return assigned_path470(
                data, core, coef, init, when, mode=mode, route=route
            )

        def ref(route="sorted", mode="erase", full=False):
            return reference_path470(
                data, core, coef, init, when, mode=mode, route=route, full=full
            )

        main = dest()
        external = ref()
        errors.append(compare_small470(main, external))
        path, hist, tags = main[:3]
        if controls:
            info.update(hist=hist.tolist(), tags=tags)
            pred["switch"] = path
            pred["switch_check"] = external[0]
            pred["switch_full"] = ref(full=True)[0]
            pred["compact_b470"] = small()[0]
            pred["full_b470"] = run(0.95, "erase", True, True)[0]
            pred["retain_c470"] = ref(mode="use")[0]
            for mode, name in (("drop", "remove_c470"), ("inverse", "reflect_c470")):
                pred[name] = dest(mode=mode)[0]
            for route in ("reverse", "flat", "pooled"):
                check = dest(route)
                errors.append(compare_small470(check, ref(route)))
                pred[route + "_c470"] = check[0]
                if route == "pooled":
                    info.update(pooled=check[1][:, :, :2, 0].tolist())
                for i, t in enumerate(when.tolist()):
                    close(path[i, : t + 2], check[0][i, : t + 2])
            for i, t in enumerate(when.tolist()):
                close(path[i, : t + 2], pred["compact_b470"][i, : t + 2])
            pred["switch_alternate"] = run(0.0)[0]
            pred["persist_a470"] = run()[0]
            pred["full_a470"] = run(direct=True, full=True)[0]
            for mode in ("drop", "inverse", "erase"):
                pred["switch_" + mode] = run(mode=mode)[0]
            for pers, key in ((0.5, "static469"), (1.0, "answer_odds469")):
                errors.append(close(run(pers)[0], pred[key]))
            errors.append(close(small(0.75)[0], pred["switch_erase"]))
            errors.append(close(small(1.0)[0], pred["answer_odds469"]))

            pred["revisit_b470"] = run(0.95)[0]
            pred["reset_half470"] = small(0.5)[0]
            pred["remove_b470"] = small(mode="drop")[0]
            pred["reflect_b470"] = small(mode="inverse")[0]
            for key, n in (
                ("static469", 2),
                ("answer_odds469", 2),
                ("switch_full", 3),
                ("remove_b470", 2),
                ("revisit_b470", 3),
            ):
                close(path[:, :n], pred[key][:, :n])
            for size in range(1, 21):
                short = assigned_path470(
                    arena.cut(data, index, size), core, coef, init, when, size=size
                )
                assert short[2] == tags[:size]
                assert torch.equal(short[0], path[:, :size]) and torch.equal(
                    short[1], hist[:, :size]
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
    switch, repair_switch = research470(data, core, public, calls, coef, pred, errors)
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
    pred["repair_switch"] = repair_switch(records)
    rank(pred["repair_switch"])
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
        switch=switch,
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
