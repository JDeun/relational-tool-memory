"""Test whether keeping conditional trust across transitions helps recovery."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_amberbrooklark import research468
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
    factors469,
    fork469,
    initial469,
    research469,
)
from rtm_repair_memodaydory_northorchardwren import (
    expand467,
    material467,
    research467,
)
from rtm_repair_memodaydory_orchardcloudauk import (
    compress469,
    prior469,
)

SEEDS = range(436101001, 436101009)


def switch_mix470(pair, x, y, edge, persistence, core, first=False, mode="use"):
    # pair is [batch, 2*k], one normalized belief over archive and rule.
    # Rows are ordered (h=0,h=1) within each archive correction candidate.
    # k=1 except at the real check, when the six explanations are folded at once.
    n, m = pair.shape
    assert m in (2, 12) and len(x) == n * m and len(edge) == len(x)
    p = persistence.view(n, 1)
    k = torch.stack((p, 1 - p, 1 - p, p), -1).reshape(n, 2, 2)
    flows = pair.reshape(n, m // 2, 2, 1) * k[:, None]
    next_mass = flows.sum((1, 2))
    assert next_mass.min() > 0
    source = flows.flatten(1, 2).transpose(1, 2) / next_mass[..., None]
    f = edge.reshape(n, m, 9, 2)[:, 0]
    f = f[:, None].expand(n, 2, 9, 2).flatten(0, 1)
    if first and mode in ("use", "erase"):
        # On the first step the two rules see the identical independent cause prior.
        assert m == 2
        v = x.unflatten(0, (n, m))
        u = y.unflatten(0, (n, m))
        close(u[:, 0], u[:, 1])
        u = u[:, 0, None].expand_as(u).flatten(0, 1)
        v = torch.einsum("bjs,bsrcmi->bjrcmi", source, v).flatten(0, 1)
        state = initial469(v, u, f, source[:, :, 1].flatten())
    else:
        v = x.unflatten(0, (n, m))[:, None] * source[:, :, :, None, None, None, None]
        w = y.unflatten(0, (n, m))[:, None]
        if mode == "erase":
            part = v[:, 1, ::2]
            pi = v.new_tensor(arena.base.MASS)[:, None, None]
            v[:, 1, ::2] = part.sum(-3, keepdim=True) * pi
        v = v.flatten(0, 1).flatten(1, 2)
        w = w.expand(-1, 2, -1, -1, -1, -1, -1).flatten(0, 1).flatten(1, 2)
        state = material467(
            compress469(v, w, f, core), "use" if mode == "erase" else mode
        )
    return next_mass, state


def switch_ref470(
    pair, joint, edge, persistence, core, first=False, full=False, mode="use"
):
    n, m = pair.shape
    assert len(joint) == n * m
    grouped = (
        (joint.unflatten(0, (n, m)) * pair[:, :, None, None, None, None])
        .unflatten(1, (-1, 2))
        .sum(1)
    )
    p = persistence.view(n, 1, 1, 1, 1, 1)
    mixed = grouped * p + grouped.flip(1) * (1.0 - p)
    if mode == "erase":
        start = grouped[:, 0]
        restored = joint.new_tensor(arena.base.MASS)[
            None, :, None, None, None
        ] * start.sum(1, keepdim=True)
        mixed[:, 1] = p[:, 0] * grouped[:, 1] + (1.0 - p[:, 0]) * restored
    mass = mixed.flatten(2).sum(2)
    next_joint = (mixed / mass[:, :, None, None, None, None]).flatten(0, 1)
    if (first and mode in ("use", "erase")) or full:
        return mass, next_joint
    f = edge.reshape(n, m, 9, 2)[:, :2].flatten(0, 1)
    x = torch.eye(9, dtype=joint.dtype)[None, :, :, None, None].expand(
        2 * n, 9, 9, 2, 2
    )
    return mass, expand467(
        material467(
            compress469(x, next_joint, f, core), "use" if mode == "erase" else mode
        )
    )


def persistence470(
    data,
    core,
    coef,
    init,
    when,
    persist=0.75,
    mode="use",
    direct=False,
    full=False,
    size=20,
):
    # A row is moved from the six archive hypotheses into the merged stream
    # only after the single real intervention has been incorporated.
    weights, p = init
    n = len(p)
    u = p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    w = arena.norm(p, 3)
    initial = (u, w, p.new_zeros(n, 6, 9, 2), p.new_zeros(n, 6, 2, 2, 28))
    state = tuple(v.flatten(0, 1).repeat_interleave(2, 0) for v in initial)
    if direct:
        state = (expand467(state),)
    assert direct or not full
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
            if direct:
                both, raw, z, edge = fork469(cur[0], obs, core, sign, coef)
                joint = both[torch.arange(len(ids)), choice]
            else:
                x, y, raw, z, _, _, edge, _ = factors469(
                    cur, obs, core, sign, coef, choice.to(p.dtype)
                )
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
                if direct:
                    weight, v = switch_ref470(
                        next_q / gain,
                        joint[ix],
                        edge[ix],
                        rate,
                        core,
                        t == 0,
                        full,
                        mode,
                    )
                    buf = (v,)
                else:
                    weight, buf = switch_mix470(
                        next_q / gain, x[ix], y[ix], edge[ix], rate, core, t == 0, mode
                    )
                dest = mass if keep else joined
                dest[rows] = (weight * gain).view(-1, count)
                for out, v in zip(live if keep else tail, buf, strict=True):
                    out[rows] = v.unflatten(0, (-1, count))
        tags.append(fingerprint(*live, *tail, mass, joined, trace[:, t], ledger[:, t]))
    return trace, ledger, tags, tail, joined


def compare470(live, dense):
    out = [close(live[j], dense[j]) for j in (0, 1, 4)]
    actual = expand467(tuple(v.flatten(0, 1) for v in live[3]))
    out.append(close(actual, dense[3][0].flatten(0, 1)))
    return max(out)


def research470(data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    info = {"method": "persist"}

    def build(records, controls):
        init = prior469(records, coef)

        def run(persist=0.75, mode="use", direct=False, full=False):
            return persistence470(
                data, core, coef, init, when, persist, mode, direct, full
            )

        main = run()
        external = run(direct=True)
        errors.append(compare470(main, external))
        path, hist, tags = main[:3]
        if controls:
            info.update(hist=hist.tolist(), tags=tags)
            pred["switch"] = path
            pred["switch_check"] = external[0]
            pred["switch_full"] = run(direct=True, full=True)[0]
            pred["switch_alternate"] = run(0.0)[0]
            for key, pers in (("static469", 0.5), ("answer_odds469", 1.0)):
                alt = run(pers)
                errors.append(close(alt[0], pred[key]))
                if pers == 1.0:
                    errors.append(close(alt[0], run(1.0, "erase")[0]))
            for mode in ("drop", "inverse", "erase"):
                alt = run(mode=mode)
                errors.append(compare470(alt, run(mode=mode, direct=True)))
                pred["switch_" + mode] = alt[0]
            for key, n in (
                ("static469", 2),
                ("answer_odds469", 2),
                ("switch_full", 3),
                ("switch_drop", 2),
                ("switch_erase", 3),
            ):
                close(path[:, :n], pred[key][:, :n])
            for size in range(1, 21):
                short = persistence470(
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
