"""Use a single selected response to allocate a fixed trust budget."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_amberbrooklark import research468
from rtm_repair_memodaydory_fieldcedarauk import (
    persistence470,
    switch_ref470,
)
from rtm_repair_memodaydory_frostorchardchat import assigned_path470, reference_path470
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
    phase,
    prior469,
)

SEEDS = range(438101001, 438101009)


def allocation471(q, b, route):
    assert q.shape == b.shape and q.shape[1] == 6
    scores = torch.where(q + b > 0, b / (q + b), 0.5)
    delta = scores - (scores * b).sum(1, keepdim=True)
    if route == "reverse":
        delta = -delta
    elif route == "flat":
        delta = torch.zeros_like(delta)
    else:
        assert route == "evidence"
    rate = 0.5 + 0.45 * delta
    close((rate * b).sum(1), torch.full_like(b[:, 0], 0.5))
    assert rate.min() >= 0.05 - 1.0e-12 and rate.max() <= 0.95 + 1.0e-12
    return rate


def before_check471(prior, obs, states, dense):
    # Only the selected rows at their actual check are passed in here.
    likelihood = obs[:, :, phase.LABEL, :]
    if dense:
        z = (states[0] * likelihood[:, None]).flatten(1).sum(1)
    else:
        sleeping, u, w, _, _ = states
        z0 = (sleeping * likelihood).flatten(1).sum(1)
        z1 = (u.sum(1).unsqueeze(2) * w * likelihood).flatten(1).sum(1)
        z = torch.stack((z0, z1), 1)
    return normalize((prior * z.reshape(-1, 12)).view(-1, 6, 2).sum(2))


def prefix471(data, index, length):
    out = arena.cut(data, index, length)
    out[7] = data[7][index, :length]
    return out


def compress471(
    prior, x, y, rest, pre, edge, stay, core, first=False, mode="use", route=None
):
    # Prior refers to current posterior weights of the source branches.
    n, m = prior.shape
    p = stay.view(n, 1)
    kernel = torch.stack((p, 1 - p, 1 - p, p), -1).reshape(n, 2, 2)
    if m == 12:
        to = route
        assert to.shape == (n, 6)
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


def dense_flow471(pair, joint, edge, persistence, core, first, full, mode, route):
    n, m = pair.shape
    if m == 2:
        return switch_ref470(pair, joint, edge, persistence, core, first, full, mode)
    assert m == 12 and not first
    # Add each archive hypothesis separately, using posterior trust mass
    # before normalizing either destination.
    j = joint.unflatten(0, (n, m))
    pi = joint.new_tensor(arena.base.MASS)[None, :, None, None, None]
    left = torch.zeros_like(j[:, 0])
    right = left.clone()
    for hypothesis in range(6):
        rule = route[:, hypothesis, None, None, None, None]
        for h in (0, 1):
            k = 2 * hypothesis + h
            z = pair[:, k, None, None, None, None] * j[:, k]
            left += z * (1.0 - rule)
            if mode == "erase" and not h:
                z = pi * z.sum(1, keepdim=True)
            right += z * rule
    mixed = torch.stack((left, right), 1)
    mass = mixed.flatten(2).sum(2)
    close(mass, torch.full_like(mass, 0.5))
    value = (mixed / mass[:, :, None, None, None, None]).flatten(0, 1)
    if full:
        return mass, value
    f = edge.reshape(n, m, 9, 2)[:, :2].flatten(0, 1)
    x = torch.eye(9, dtype=joint.dtype)[None, :, :, None, None].expand(
        2 * n, 9, 9, 2, 2
    )
    return mass, expand467(material467(compress469(x, value, f, core), "use"))


def path471(
    data,
    core,
    coef,
    init,
    when,
    *,
    route="evidence",
    dense=False,
    full=False,
    mode="use",
    size=20,
):
    assert not full or dense
    weights, p = init
    n = len(p)
    u = p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    first = (u, arena.norm(p, 3), p.new_zeros(n, 6, 9, 2), p.new_zeros(n, 6, 2, 2, 28))
    width = 2 if dense else 1
    if dense:
        joint = expand467(tuple(v.flatten(0, 1) for v in first))
        live = (joint.unflatten(0, (n, 6)).repeat_interleave(2, 1),)
    else:
        live = (p.clone(), *first)
    tail = tuple(v[:, :width].clone() for v in live)
    mass = weights.repeat_interleave(2, 1) * 0.5
    joined = p.new_full((n, 2), 0.5)
    trace = p.new_zeros(n, size, 4)
    ledger = p.new_zeros(n, size, 12, 2)
    signal = p.new_zeros(n, 3, 6)
    tags = []
    for t in range(size):
        for active in (True, False):
            group = ((when >= t) == active).nonzero().flatten()
            if not len(group):
                continue
            count = 6 if active else 1
            prior = (mass if active else joined)[group]
            cur = tuple(v[group].flatten(0, 1) for v in (live if active else tail))
            ids = group.repeat_interleave(count * width)
            sign, mask, table, obs = tick(data, ids, t)
            if dense:
                both, raw, z, edge = fork469(cur[0], obs, core, sign, coef)
                joint = both[torch.arange(len(ids)), torch.arange(len(ids)) % 2]
                answer = read466(raw, mask, table)
            else:
                x, y, rest, pre, raw, z, edge = blind470(cur, obs, core, sign, coef)
                answer = read466(
                    raw.flatten(0, 1),
                    mask.repeat_interleave(2, 0),
                    table.repeat_interleave(2, 0),
                )
            z = z.view_as(prior)
            post = normalize(prior * z)
            ledger[group, t, : count * 2] = torch.stack((post, z), 2)
            trace[group, t] = (
                post[:, :, None] * answer.reshape(len(group), -1, 4)
            ).sum(1)
            for keep in (True, False) if active else (False,):
                take = (when[group] > t) == keep
                if not take.any():
                    continue
                rows = group[take]
                ix = take.repeat_interleave(count * width)
                copies = 6 if keep else 1
                pair = post[take].reshape(len(rows) * copies, -1)
                gain = pair.sum(1, keepdim=True)
                stay = p.new_full((len(pair),), 0.95)
                alloc = None
                if active and not keep:
                    q = before_check471(
                        prior[take],
                        data[7][ids[ix], t],
                        tuple(v[ix] for v in cur),
                        dense,
                    )
                    b = post[take].reshape(-1, 6, 2).sum(2)
                    alloc = allocation471(q, b, route)
                    signal[rows] = torch.stack((q, b, alloc), 1)
                if dense:
                    reset = "use" if mode == "retain" else "erase"
                    w, v = dense_flow471(
                        pair / gain,
                        joint[ix],
                        edge[ix],
                        stay,
                        core,
                        t == 0,
                        full,
                        reset,
                        alloc,
                    )
                    buf = (v,)
                else:
                    w, buf = compress471(
                        pair / gain,
                        x[ix],
                        y[ix],
                        rest[ix],
                        pre[ix],
                        edge[ix],
                        stay,
                        core,
                        t == 0,
                        mode,
                        alloc,
                    )
                dest = mass if keep else joined
                dest[rows] = (w * gain).view(-1, 2 * copies)
                for out, v in zip(live if keep else tail, buf, strict=True):
                    out[rows] = v.unflatten(0, (-1, copies * width))
        tags.append(
            fingerprint(*live, *tail, mass, joined, trace[:, t], ledger[:, t], signal)
        )
    return trace, ledger, tags, tail, joined, signal


def research471(data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    info = {"method": "evidence"}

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

        def trial(**kw):
            return path471(data, core, coef, init, when, **kw)

        main = trial()
        external = trial(dense=True)
        errors.extend([compare_small470(main, external), close(main[5], external[5])])
        path, hist, tags = main[:3]
        if controls:
            pred["switch"] = path
            pred["switch_check"] = external[0]
            pred["switch_full"] = trial(dense=True, full=True)[0]
            info.update(hist=hist.tolist(), tags=tags, evidence=main[5].tolist())
            pred["ordered470"] = dest()[0]
            pred["dense470"] = ref(full=True)[0]
            pred["compact_b470"] = small()[0]
            pred["full_b470"] = run(0.95, "erase", True, True)[0]
            pred["retain_c470"] = ref(mode="use")[0]
            for mode, name in (("drop", "remove_c470"), ("inverse", "reflect_c470")):
                pred[name] = dest(mode=mode)[0]
            for route in ("reverse", "flat", "pooled"):
                check = dest(route)

                pred[route + "_c470"] = check[0]
                if route == "flat":
                    info.update(flat=check[1][:, :, :2, 0].tolist())
            pred["switch_alternate"] = run(0.0)[0]
            pred["persist_a470"] = run()[0]
            pred["full_a470"] = run(direct=True, full=True)[0]
            for mode in ("drop", "inverse", "erase"):
                pred["switch_" + mode] = run(mode=mode)[0]
            pred["revisit_b470"] = run(0.95)[0]
            pred["reset_half470"] = small(0.5)[0]
            pred["remove_b470"] = small(mode="drop")[0]
            pred["reflect_b470"] = small(mode="inverse")[0]

            pred["retain471"] = trial(dense=True, mode="retain")[0]
            pred["remove471"] = trial(mode="drop")[0]
            pred["reflect471"] = trial(mode="inverse")[0]
            pred["reverse471"] = trial(route="reverse")[0]
            even = trial(route="flat")
            errors.extend(
                [
                    close(even[0], pred["flat_c470"]),
                    close(even[1][:, :, :2, 0], hist.new_tensor(info["flat"])),
                ]
            )
            for i, t in enumerate(when.tolist()):
                for key in ("flat_c470", "reverse471", "ordered470", "compact_b470"):
                    close(path[i, : t + 2], pred[key][i, : t + 2])
            for size in range(1, 21):
                short = path471(
                    prefix471(data, index, size), core, coef, init, when, size=size
                )
                assert short[2] == tags[:size]
                assert torch.equal(short[0], path[:, :size]) and torch.equal(
                    short[1], hist[:, :size]
                )
                assert torch.equal(short[5], main[5] * (when < size)[:, None, None])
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
def study(seeds, experiment=research471, scheme=None, method="hedge"):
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
    switch, repair_switch = experiment(data, core, public, calls, coef, pred, errors)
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
