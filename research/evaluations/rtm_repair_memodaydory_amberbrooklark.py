"""Mix transition strengths while storing one signed wire vector per sign."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_dunevalefinch import early468 as ungated
from rtm_repair_memodaydory_goldbirchrail import edges466, read466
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
    prior,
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
    forward467,
    material467,
    research467,
)
from rtm_repair_memodaydory_stonearchvireo import (
    full_early468 as full_baseline,
)
from rtm_repair_memodaydory_stonearchvireo import (
    lift468,
    pack_sources468,
    tail468,
)

SEEDS = range(432501001, 432501009)


def thin468(current, obs, core, edge):
    # Share the current normalized observation and diffusion between the two transitions.
    u, _w, _d, _g = current
    x, y, raw, z, r1 = filtered467(current, obs, core)
    now = (u * y[:, 0].sum(2).unsqueeze(1)).sum((2, 3))
    old = u.sum((2, 3))
    features = torch.stack(
        (torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)),
        1,
    )
    r0 = (
        0.5
        * u.new_tensor(core[2]).sigmoid()
        * (features @ u.new_tensor(core[3:])).sigmoid()
    )
    pi = u.new_tensor(arena.base.MASS)[None, :, None, None]
    reference = u + r0[:, None, None, None] * (pi * u.sum(1, keepdim=True) - u)
    null = torch.stack([reference, torch.zeros_like(reference)], 1)
    diff = x - null
    # The two bit differences sum to zero, including after wire diffusion.
    coefficient = (diff * edge[:, None, :, :, None]).sum(2)
    flow = (coefficient.unsqueeze(3) * y).sum(1)
    raw_gap = flow[..., 1] - flow[..., 0]
    gap = 0.9 * raw_gap + 0.05 * (raw_gap[:, :, N0] + raw_gap[:, :, N1])
    return null, diff, y, raw, z, r0, r1, gap


def thin_evidence468(z, obs, last, alpha):
    difference = (last * (obs[..., 0] - obs[..., 1])).sum((1, 2))
    low = z - alpha * difference
    high = z + (1 - alpha) * difference
    assert min(low.amin(), high.amin()) > 0.0
    return low, high


def vote468(z, obs, last, weights, t, style):
    # All experts are scored on a single recurrent history, starting at t=2.
    grid = z.new_tensor([0.0, 0.5, 1.0])
    mean = weights @ grid
    if style == "half":
        mean = torch.full_like(mean, 0.5)
    if style == "anti":
        mean = 1.0 - mean
    low = high = z
    if t >= 3:
        low, high = thin_evidence468(z, obs, last, mean)
        likelihood = low[:, None] + (high - low)[:, None] * grid
        if style == "hedge":
            close((weights * likelihood).sum(1), z)
        weights = normalize(weights * likelihood)
    alpha = weights @ grid
    if style == "half":
        alpha = torch.full_like(alpha, 0.5)
    if style == "anti":
        alpha = 1.0 - alpha
    if t < 2:
        alpha = torch.ones_like(alpha)
    return alpha, weights, low, high


def early468(data, core, init, when, mode="use", size=20, override=None):
    # Keep conditional memories independent through the actual confirmation.
    if mode not in ("hedge", "half", "anti"):
        return ungated(data, core, init, when, mode, size, override)
    weights, p = init
    n = len(p)
    left = (
        p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    )
    right = arena.norm(p, 3)
    current = (left, right, p.new_zeros(n, 6, 9, 2), p.new_zeros(n, 6, 2, 2, 10))
    mass = weights.clone()
    trace = p.new_zeros(n, size, 4)
    density = p.new_zeros(n, size, 6)
    post = p.new_zeros(n, size, 6)
    prior_mass = p.new_zeros(n, size, 6)
    endx = p.new_zeros(n, 6, 4, 9, 2, 2)
    endy = p.new_zeros(n, 6, 4, 2, 10, 2)
    last = p.new_zeros(n, 9, 2)
    fingerprints = []
    summaries = p.new_zeros(n, 6, 2, 10)
    scores = p.new_full((n, 6, 3), 1.0 / 3.0)
    log = p.new_zeros(n, size, 6, 6)
    answers = p.new_zeros(n, size, 6, 4)
    for t in range(size):
        ids = (when >= t).nonzero().flatten()
        if not len(ids):
            break
        idx = ids.repeat_interleave(6)
        sign, mask, table, obs = tick(data, idx, t)
        u, w, d, g = [v[ids].flatten(0, 1) for v in current]
        edge = edges466(u, core, sign)
        null, diff, y, raw, z, r0, r1, gap = thin468((u, w, d, g), obs, core, edge)
        alpha, new, low, high = vote468(
            z, obs, summaries[ids].flatten(0, 1), scores[ids].flatten(0, 1), t, mode
        )
        scores[ids] = new.view(-1, 6, 3)
        log[ids, t] = torch.cat((torch.stack((alpha, low, high), 1), new), 1).view(
            -1, 6, 6
        )
        summaries[ids] = gap.unflatten(0, (-1, 6))
        a, b = pack_sources468(null + alpha[:, None, None, None, None] * diff, y, edge)
        rho = r0 + alpha * (r1 - r0)
        ans = read466(raw, mask, table)
        before = mass[ids]
        likelihood = z.view(-1, 6)
        prop = normalize(before * likelihood) if override is None else override[ids, t]
        answers[ids, t] = ans.view(-1, 6, 4)
        trace[ids, t] = (prop[..., None] * ans.view(-1, 6, 4)).sum(1)
        prior_mass[ids, t] = before
        density[ids, t] = likelihood
        post[ids, t] = prop
        mass[ids] = prop
        done = when[ids] == t
        if done.any():
            dst = ids[done]
            endx[dst] = (
                a.unflatten(0, (-1, 6))[done] * prop[done, :, None, None, None, None]
            )
            endy[dst] = b.unflatten(0, (-1, 6))[done]
            last[dst] = edge.view(-1, 6, 9, 2)[done, 0]
        keep = (~done).repeat_interleave(6)
        if keep.any():
            if t == 0:
                left, right = a[keep], b[keep]
                v = (left * right.sum(3).unsqueeze(2)).sum(1)
                r = arena.norm((right * left.sum(2).unsqueeze(3)).sum(1), 2)
                updated = lift468(v, r, edge[keep])
            else:
                info = compress467(a[keep], b[keep], edge[keep], core)
                updated = material467(info)
            for v, q in zip(current, updated, strict=True):
                v[ids[~done]] = q.unflatten(0, (-1, 6))
        fingerprints.append(
            fingerprint(
                ids,
                *[q[ids] for q in current],
                prop,
                z,
                rho,
                trace[ids, t],
                summaries[ids],
                log[ids, t],
            )
        )
    packed = compress467(endx.flatten(1, 2), endy.flatten(1, 2), last, core)
    return (
        trace,
        packed,
        mass,
        post,
        prior_mass,
        density,
        fingerprints,
        endx,
        endy,
        last,
        answers,
        log,
    )


def full_early468(
    data, core, init, when, mode="use", size=20, override=None, policy=None
):
    # Dense direct computation. "full" allows the dense state to persist.
    if policy is None:
        return full_baseline(data, core, init, when, mode, size, override)
    weights, p = init
    n = len(p)
    current = (
        p.unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None, None]
    )
    start = weights.clone()
    prefix = p.new_zeros(n, size, 4)
    probs = p.new_zeros(n, size, 6)
    whole = p.new_zeros(n, 9, 2, 10, 2)
    last = p.new_zeros(n, 9, 2)
    for t in range(size):
        ids = (when >= t).nonzero().flatten()
        if not len(ids):
            break
        idx = ids.repeat_interleave(6)
        sign, mask, table, obs = tick(data, idx, t)
        state = current[ids].flatten(0, 1)

        def step(q, sign=sign, mask=mask, table=table, obs=obs, idx=idx):
            return base.transition(
                base.Policy(),
                core,
                sign,
                mask,
                table,
                obs,
                p.new_zeros(len(idx), 32),
                joint=q,
            )

        ans, z, _rho, moved = step(state)
        if t >= 2:
            alpha = policy[ids, t, :, 0].flatten()[:, None, None, None, None]
            null = state.sum(3, keepdim=True) * arena.norm(
                state.sum(1, keepdim=True), 3
            )
            other = step(null)[3]
            moved = alpha * moved + (1.0 - alpha) * other
        edge = edges466(moved, core, sign)
        prop = (
            normalize(start[ids] * z.view(-1, 6))
            if override is None
            else override[ids, t]
        )
        prefix[ids, t] = (ans.view(-1, 6, 4) * prop[..., None]).sum(1)
        probs[ids, t] = prop
        start[ids] = prop
        finish = when[ids] == t
        if finish.any():
            dst = ids[finish]
            whole[dst] = (
                moved.unflatten(0, (-1, 6))[finish]
                * prop[finish, :, None, None, None, None]
            ).sum(1)
            last[dst] = edge.view(-1, 6, 9, 2)[finish, 0]
        keep = (~finish).repeat_interleave(6)
        if keep.any():
            v = moved[keep]
            if t:
                v = expand467(material467(dense467(v, edge[keep], core)))
            current[ids[~finish]] = v.unflatten(0, (-1, 6))
    return prefix, dense467(whole, last, core), start, probs, whole


def research468(method, data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    info = {"method": method}

    def build(records, controls):
        init = prior(records, coef)

        def start(mode, weights=None):
            return early468(data, core, init, when, mode, override=weights)

        def end(row, mode="use", dense=False):
            return forward467(core, data, when, row[0], row[1], mode=mode, dense=dense)[
                0
            ]

        main = start(method)
        path, logs, tags, _ = forward467(core, data, when, main[0], main[1])
        dense = full_early468(data, core, init, when, method, policy=main[11])
        for j in (0, 2, 3):
            errors.append(close(main[j], dense[j]))
        for a1, b1 in zip(main[1], dense[1], strict=True):
            close(a1, b1)
        errors.append(
            close(torch.einsum("bhrcsi,bhrski->bcski", main[7], main[8]), dense[4])
        )
        external = end(dense, dense=True)
        errors.append(close(path, external))
        if controls:

            def record(row):
                return {
                    k: row[j].tolist()
                    for j, k in ((3, "posterior"), (5, "evidence"), (10, "answers"))
                }

            drop = start("drop")
            state = start(method, drop[3])
            weight = start("drop", main[3])
            for left, right in ((state, main), (weight, drop)):
                for j in (5, 10):
                    close(left[j], right[j])
            info.update(live=record(main), drop=record(drop), prior=init[0].tolist())
            info["trust"] = main[11].tolist()
            close(main[11], state[11])
            pred["half468"] = end(start("half"))
            pred["anti468"] = end(start("anti"))
            pred["score468"] = end(start("score"))
            pred["always468"] = end(start("lift"))
            pred["recent468"] = end(start("recent"))
            pred["opposite468"] = end(start("opposite"))
            pred["early"] = path
            pred["early_check"] = external
            pred["early_state"] = end(state)
            pred["early_weight"] = end(weight)
            pred["early_alone"] = end(main, "drop")
            pred["early_opposite"] = end(main, "inverse")
            pred["early_swap"] = end(start("inverse"))
            pred["early_project"] = end(start("use"))
            first = start("once")
            pred["early_once"] = end(first)
            exact = full_early468(data, core, init, when, "full")
            pred["early_exact"] = tail468(data, core, when, exact)
            pred["early_exact_head"] = end(exact)
            close(end(drop), pred["triplet"])
            close(end(drop, "drop"), pred["neutral"])
            close(main[0][:, :2], drop[0][:, :2])
            close(main[3][:, :2], drop[3][:, :2])
            for alt in (first, exact):
                for j in (0, 3):
                    close(main[j][:, :3], alt[j][:, :3])
            for size in range(1, 21):
                clipped = arena.cut(data, index, size)
                fragment = early468(clipped, core, init, when, method, size)
                for j in (0, 3, 4, 5, 10, 11):
                    assert torch.equal(fragment[j], main[j][:, :size])
                assert fragment[6] == main[6][:size]
                done = when < size
                for j in (7, 8, 9):
                    assert torch.equal(fragment[j][done], main[j][done])
                part, signals, short, _ = forward467(
                    core, clipped, when, fragment[0], fragment[1], size=size
                )
                assert torch.equal(part, path[:, :size]) and short == tags[:size]
                for k in logs:
                    assert torch.equal(logs[k][:, :size], signals[k])
        return path, main[6], tags

    path, before, after = build(public, True)
    info.update(before=before, after=after)

    def correct(records):
        clean = [flip(v[0], v[1]) for v in records]
        fixed, b, a = build(clean, False)
        for source, previous, head, tail in (
            (public, path, before, after),
            (clean, fixed, b, a),
        ):
            again, h, t = build(source, False)
            assert h == head and t == tail and torch.equal(previous, again)
        info.update(restored_before=b, restored_after=a)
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
