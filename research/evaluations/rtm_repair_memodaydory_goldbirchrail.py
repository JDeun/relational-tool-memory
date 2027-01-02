"""Preserve a signed cause by wire interaction through the latent bit transition."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_firhavenlark import split_sources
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

SEEDS = range(428101001, 428101009)


def zero_mean466(weights, features, axis):
    mass = weights.sum(axis, keepdim=True)
    center = (weights * features).sum(axis, keepdim=True) / mass.clamp_min(1.0e-30)
    x = weights * (features - center)
    scale = x.square().sum(axis, keepdim=True).sqrt()
    return torch.where(
        scale > 1.0e-12, x / scale.clamp_min(1.0e-12), torch.zeros_like(x)
    )


def directions466(u, w, edge, feature):
    # u[b,c,s,i], w[b,s,k,i]. The sign in the two bit slices is opposite.
    mass = u.sum(1, keepdim=True)
    cond = u / mass.clamp_min(1.0e-30)
    d = zero_mean466(cond.amin(-1), edge, 1)
    e = zero_mean466(w.amin(-1), feature, 2)
    return d, e


def limits466(u, w, d, e):
    # The extremal ratio factorizes once each factor's sign is fixed.
    def least(mass, axis, dim):
        denom = axis.abs().clamp_min(1.0e-100).unsqueeze(-1)
        ratio = mass / denom
        return [
            torch.where((axis * sign > 0).unsqueeze(-1), ratio, torch.inf).amin(dim)
            for sign in (1.0, -1.0)
        ]

    c0, c1 = least(u, d, 1)
    k0, k1 = least(w, e, 2)
    same = torch.minimum(c0 * k0, c1 * k1)
    diff = torch.minimum(c0 * k1, c1 * k0)
    valid = ((d.abs().sum(1) > 0) & (e.abs().sum(2) > 0)).unsqueeze(-1)
    return torch.where(valid, -same, 0.0), torch.where(valid, diff, 0.0)


class Signed:
    name = "opposite_bits"

    def coefficients(self, goal, low, high):
        lo = torch.maximum(low[..., 0], -high[..., 1])
        hi = torch.minimum(high[..., 0], -low[..., 1])
        t = ((goal[..., 0] - goal[..., 1]) * 0.5).clamp(min=lo, max=hi)
        return torch.stack((t, -t), -1)

    def variants(self):
        return {}


def compress466(x, y, edge, feature):
    u = (x * y.sum(3).unsqueeze(2)).sum(1)
    raw = (y * x.sum(2).unsqueeze(3)).sum(1)
    assert u.amin() >= -1.0e-12 and raw.amin() >= -1.0e-12
    u = u.clamp_min(0.0)
    w = raw.clamp_min(0.0) / u.sum(1).unsqueeze(2).clamp_min(1.0e-30)
    d, e = directions466(u, w, edge, feature)
    a = (x * d[:, None, :, :, None]).sum(2)
    b = (y * e[:, None, :, :, None]).sum(3)
    product = (u * d[..., None]).sum(1) * (w * e[..., None]).sum(2)
    goal = (a * b).sum(1) - product
    return (u, w, d, e, goal, *limits466(u, w, d, e))


def expand466(info, theta):
    u, w, d, e = info[:4]
    return (
        u.unsqueeze(3) * w.unsqueeze(1)
        + d[:, :, :, None, None] * e[:, None, :, :, None] * theta[:, None, :, None, :]
    )


def dense466(joint, edge, feature):
    u = joint.sum(3)
    w = joint.sum(1) / u.sum(1).unsqueeze(2).clamp_min(1.0e-30)
    d, e = directions466(u, w, edge, feature)
    basis = d[:, :, :, None, None] * e[:, None, :, :, None]
    prod = u.unsqueeze(3) * w.unsqueeze(1)
    target = ((joint - prod) * basis).sum((1, 3))
    return u, w, d, e, target, *limits466(u, w, d, e)


def edges466(u, core, sign):
    return arena.base.switches(u, *(u.new_tensor(core[:2]).sigmoid() * 0.8), sign)


def filtered466(state, obs, core, reference_rho=None):
    u, w, d, e, theta = state
    # Two signed factors per old bit, with global normalization.
    x = torch.stack([u, d[..., None] * theta[:, None, :, :]], 1)
    y = torch.stack([w, e[..., None].expand_as(w)], 1)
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


def transport466(x, y, edge, feature):
    # Switch each cause and diffuse wires, then project without forming [c,w].
    y = 0.9 * y + 0.05 * (y[:, :, :, N0, :] + y[:, :, :, N1, :])
    switch = x * edge[:, None, :, :, None]
    x = torch.cat([x - switch, switch.flip(-1)], 1)
    y = torch.cat([y, y.flip(-1)], 1)
    return compress466(x, y, edge, feature)


def initial466(data, core, init, when):
    # Keep the two incoming products for each of the six hypotheses until projection.
    weights, p = init
    n = len(p)
    left = (
        p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    )
    right = arena.norm(p, 3)
    start = weights.clone()
    before, after = torch.empty_like(start), torch.empty_like(start)
    leaves = p.new_zeros(n, 6, 2, 9, 2, 2)
    channels = p.new_zeros(n, 6, 2, 2, 10, 2)
    edge = p.new_zeros(n, 9, 2)
    prefix = p.new_zeros(n, 20, 4)
    for t in range(int(when.max()) + 1):
        ids = (when >= t).nonzero().flatten()
        idx = ids.repeat_interleave(6)
        l, v = left[ids].flatten(0, 1), right[ids].flatten(0, 1)
        extra = arena.state.compact_step(l, v, data[7][idx, t])[2]
        u, w, z, ans = arena.step(data, t, idx, core, l, v, False)
        b = normalize(start[ids] * extra.view(-1, 6))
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
            before[done], after[done] = b[end], q[end]

    def descriptor(probs):
        return base.Policy().trust(probs, left, right)[:, 10:30].reshape(n, 2, 10)

    feature = descriptor(after)
    early = descriptor(before)
    x = (leaves * after[:, :, None, None, None, None]).flatten(1, 2)
    y = channels.flatten(1, 2)
    packed = compress466(x, y, edge, feature)
    old_info = compress466(x, y, edge, early)
    alt = compress466(left * after[:, :, None, None, None], right, edge, feature)
    return prefix, feature, packed, alt, early, old_info, edge


def partial466(info, ids):
    return tuple(v[ids] for v in info)


def propose466(policy, info, mode, age):
    goal, low, high = info[4:]
    sign = -1.0 if mode == "inverse" else 1.0
    value = policy.coefficients(goal * sign, low, high)
    if mode == "drop":
        value = torch.zeros_like(value)
    if mode == "first":
        value = value * (age == 1)[:, None, None]
    if mode == "later":
        value = value * (age > 1)[:, None, None]
    assert (low <= value + 1.0e-12).all() and (value <= high + 1.0e-12).all()
    return value


def read466(raw, mask, table):
    return arena.base.answers(raw, mask, table)


def record466(n, like, size):
    signals = {
        name: like.new_zeros(n, size, 2, 2) for name in ("goal", "lo", "hi", "theta")
    }
    signals["rho"] = like.new_zeros(n, size)
    signals["z"] = like.new_zeros(n, size)
    return signals


def follow466(
    policy,
    core,
    data,
    when,
    prefix,
    feature,
    initial,
    mode="keep",
    size=20,
    force=None,
    dense=False,
):
    info = tuple(x.clone() for x in initial)
    result = prefix[:, :size].clone()
    n = len(when)
    logs = record466(n, feature, size)
    hashes = []
    local = prefix.clone()
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            hashes.append(None)
            continue
        sign, mask, table, obs = tick(data, ids, t)
        before = partial466(info, ids)
        theta = propose466(policy, before, mode, t - when[ids])
        edge = edges466(before[0], core, sign)
        if dense:
            joint = expand466(before, theta)
            assert joint.amin() >= -1.0e-10
            ans, z, rho, moved = base.transition(
                base.Policy(),
                core,
                sign,
                mask,
                table,
                obs,
                feature.new_zeros(len(ids), 32),
                joint=joint,
            )
            packed = dense466(moved, edge, feature[ids])
        else:
            x, y, raw, z, rho = filtered466(
                (*before[:4], theta),
                obs,
                core,
                None if force is None else force[ids, t],
            )
            packed = transport466(x, y, edge, feature[ids])
            ans = read466(raw, mask, table)
        if mode == "drop" and force is None:
            local[ids[when[ids] == t - 1], t] = ans[when[ids] == t - 1]
            if t + 1 < size:
                temp = propose466(policy, before, "keep", t - when[ids])
                a, b, *_ = filtered466((*before[:4], temp), obs, core)
                moved = transport466(a, b, edge, feature[ids])
                _, next_mask, next_table, event = tick(data, ids, t + 1)
                raw = moved[0].sum(1).unsqueeze(2) * moved[1] * event
                raw = raw / raw.sum((1, 2, 3), keepdim=True)
                local[ids, t + 1] = read466(raw, next_mask, next_table)
        result[ids, t] = ans
        for k, v in zip(
            ("goal", "lo", "hi", "theta", "rho", "z"),
            (*before[4:], theta, rho, z),
            strict=True,
        ):
            logs[k][ids, t] = v
        hashes.append(fingerprint(ids, *packed, theta, rho, z, ans))
        for dest, src in zip(info, packed, strict=True):
            dest[ids] = src
    return result, logs, hashes, local[:, :size]


def research466(scheme, data, core, public, calls, coef, pred, errors):
    when = torch.tensor([a[0] for a in calls])
    index = torch.arange(len(when))

    def build(records, controls):
        init = prior(records, coef)
        prefix, feature, state, alt, early, pre, edge = initial466(
            data, core, init, when
        )
        standard = opening(data, core, init, when)
        close(prefix, standard[0])
        ref = dense466(standard[-1], edge, feature)
        for left, right in zip(state, ref, strict=True):
            close(left, right)
        for left, right in zip(alt, dense466(standard[-2], edge, feature), strict=True):
            close(left, right)
        params = core, data, when, prefix, feature, state
        path, logs, hashes, _ = follow466(scheme, *params)
        external, trace, _, _ = follow466(
            scheme, core, data, when, prefix, feature, ref, dense=True
        )
        errors.append(close(path, external))
        for k in logs:
            close(logs[k], trace[k])
        if controls:
            pred["triplet"] = path
            pred["triplet_check"] = external
            neutral, baseline, _, instant = follow466(scheme, *params, mode="drop")
            errors.append(close(neutral, pred["neutral"]))
            pred["instant"] = instant
            pred["locked"] = follow466(scheme, *params, force=baseline["rho"])[0]
            pred["rho_only"] = follow466(
                scheme, *params, mode="drop", force=logs["rho"]
            )[0]
            for key, mode in (
                ("first_only", "first"),
                ("no_first", "later"),
                ("inverse", "inverse"),
            ):
                pred[key] = follow466(scheme, *params, mode=mode)[0]
            pred["mixed_start"] = follow466(
                scheme, core, data, when, prefix, feature, alt
            )[0]
            pred["pre_feature"] = follow466(
                scheme, core, data, when, prefix, early, pre
            )[0]
            for key, rule in scheme.variants().items():
                pred[key] = follow466(rule, *params)[0]
            close(path[index, when + 1], neutral[index, when + 1])
            for key in ("first_only", "instant"):
                close(path[index, when + 2], pred[key][index, when + 2])
            close(neutral[index, when + 2], pred["no_first"][index, when + 2])
            for size in range(1, 21):
                cut = arena.cut(data, index, size)
                partial, signal, tag, _ = follow466(
                    scheme, core, cut, when, prefix, feature, state, size=size
                )
                assert tag == hashes[:size] and torch.equal(partial, path[:, :size])
                for k, v in logs.items():
                    assert torch.equal(v[:, :size], signal[k])
        return path, hashes, logs, feature

    path, h, m, f = build(public, True)
    info = {
        "name": scheme.name,
        "hashes": h,
        "feature": f.tolist(),
        "signals": {k: v.tolist() for k, v in m.items()},
    }

    def correction(records):
        clean = [flip(v[0], v[1]) for v in records]
        fixed, ch, cs, cf = build(clean, False)
        for source, previous, digest, signals, feature in (
            (public, path, h, m, f),
            (clean, fixed, ch, cs, cf),
        ):
            again, tags, log, feats = build(source, False)
            assert (
                tags == digest
                and torch.equal(again, previous)
                and torch.equal(feature, feats)
            )
            for k in signals:
                assert torch.equal(signals[k], log[k])
        info.update(corrected=ch, clean_feature=cf.tolist())
        return fixed

    return info, correction


@torch.no_grad()
def study(seeds, scheme=None):
    policy = old.Policy()
    scheme = scheme or Signed()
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
    interaction, correct = research466(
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
