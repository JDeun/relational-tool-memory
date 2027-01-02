"""Preserve a signed cause by wire interaction through the latent bit transition."""

import json

import rtm_repair_memodaydory_juniperbrooktern as base
import rtm_repair_memodaydory_rainmeadowhawk as old
import torch
from rtm_repair_memodaydory_goldbirchrail import (
    dense466,
    edges466,
    expand466,
    filtered466,
    follow466,
    initial466,
    partial466,
    propose466,
    read466,
    record466,
    transport466,
)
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
    opening,
    prior,
    rank,
    revise,
    targets,
    tick,
    train,
    training,
)
from rtm_repair_memodaydory_winterpineibis import Free

SEEDS = range(428501001, 428501009)


class Trust(Free):
    name = "trust_interaction"

    def variants(self):
        return {**super().variants(), "independent_bits": Free()}


def refresh466(prob, count, z0, z1, mode):
    informative = (z0 - z1).abs() > 1.0e-12
    n = count + informative.to(count.dtype)
    q = prob + (0.5 - prob) / n.clamp_min(1)
    score = (1 - q) * z0 + q * z1
    posterior = torch.where(informative, q * z1 / score.clamp_min(1.0e-30), prob)
    if mode == "soft":
        strength = posterior
    elif mode == "ramp":
        strength = (2 * posterior - 1).clamp_min(0)
    else:
        strength = (posterior > 0.5 + 1.0e-12).to(prob.dtype)
    return posterior, n, torch.where(n > 0, strength, torch.ones_like(prob))


def branch466(before, theta, obs, core, sign, feature):
    x, y, *_ = filtered466((*before[:4], theta), obs, core)
    u, w, *_ = transport466(x, y, edges466(before[0], core, sign), feature)
    return u.sum(1).unsqueeze(2) * w


def schedule466(
    policy, core, data, when, prefix, feature, initial, size=20, mode="hard"
):
    info = tuple(x.clone() for x in initial)
    n = len(when)
    prob = prefix.new_full((n,), 0.5)
    count = prefix.new_zeros(n)
    zero = prefix.new_zeros(n, 2, 10, 2)
    one = zero.clone()
    signals = {
        k: prefix.new_zeros(n, size) for k in ("p", "count", "weight", "z0", "z1")
    }
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        sign, _, _, obs = tick(data, ids, t)
        before = partial466(info, ids)
        p0 = (zero[ids] * obs).sum((1, 2, 3))
        p1 = (one[ids] * obs).sum((1, 2, 3))
        prob[ids], count[ids], weight = refresh466(prob[ids], count[ids], p0, p1, mode)
        theta = policy.coefficients(*before[4:])
        zero[ids] = branch466(
            before, torch.zeros_like(theta), obs, core, sign, feature[ids]
        )
        one[ids] = branch466(before, theta, obs, core, sign, feature[ids])
        amount = 0.0 if mode == "shadow" else weight[:, None, None]
        x, y, *_ = filtered466((*before[:4], theta * amount), obs, core)
        moved = transport466(x, y, edges466(before[0], core, sign), feature[ids])
        if mode != "shadow" and mode not in ("ramp", "soft"):
            check = torch.where(weight[:, None, None, None] > 0, one[ids], zero[ids])
            close(moved[0].sum(1).unsqueeze(2) * moved[1], check)
        for dest, src in zip(info, moved, strict=True):
            dest[ids] = src
        for key, val in zip(
            ("p", "count", "weight", "z0", "z1"),
            (prob[ids], count[ids], weight, p0, p1),
            strict=True,
        ):
            signals[key][ids, t] = val
    return signals


def timed466(
    policy,
    weights,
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
        theta = (
            propose466(policy, before, mode, t - when[ids])
            * weights[ids, t, None, None]
        )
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
                temp = (
                    propose466(policy, before, "keep", t - when[ids])
                    * weights[ids, t, None, None]
                )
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
        votes = schedule466(scheme, *params)
        weights = votes["weight"]
        path, logs, hashes, _ = timed466(scheme, weights, *params)
        external, trace, _, _ = timed466(
            scheme, weights, core, data, when, prefix, feature, ref, dense=True
        )
        errors.append(close(path, external))
        for k in logs:
            close(logs[k], trace[k])
        if controls:
            pred["triplet"] = path
            pred["triplet_check"] = external
            neutral, baseline, _, instant = timed466(
                scheme, weights, *params, mode="drop"
            )
            errors.append(close(neutral, pred["neutral"]))
            pred["instant"] = instant
            pred["locked"] = timed466(scheme, weights, *params, force=baseline["rho"])[
                0
            ]
            pred["rho_only"] = timed466(
                scheme, weights, *params, mode="drop", force=logs["rho"]
            )[0]
            for key, mode in (
                ("first_only", "first"),
                ("no_first", "later"),
                ("inverse", "inverse"),
            ):
                pred[key] = timed466(scheme, weights, *params, mode=mode)[0]
            pred["mixed_start"] = timed466(
                scheme, weights, core, data, when, prefix, feature, alt
            )[0]
            pred["pre_feature"] = timed466(
                scheme, weights, core, data, when, prefix, early, pre
            )[0]
            for key, mode in (
                ("soft_trust", "soft"),
                ("ramp_trust", "ramp"),
                ("shadow_trust", "shadow"),
            ):
                strength = schedule466(scheme, *params, mode=mode)["weight"]
                pred[key] = timed466(scheme, strength, *params)[0]
            for key, rule in scheme.variants().items():
                pred[key] = follow466(rule, *params)[0]
            close(path[index, when + 1], neutral[index, when + 1])
            for key in ("first_only", "instant"):
                close(path[index, when + 2], pred[key][index, when + 2])
            close(neutral[index, when + 2], pred["no_first"][index, when + 2])
            for size in range(1, 21):
                cut = arena.cut(data, index, size)
                parts = schedule466(
                    scheme, core, cut, when, prefix, feature, state, size=size
                )
                for k in votes:
                    assert torch.equal(votes[k][:, :size], parts[k])
                partial, signal, tag, _ = timed466(
                    scheme,
                    parts["weight"],
                    core,
                    cut,
                    when,
                    prefix,
                    feature,
                    state,
                    size=size,
                )
                assert tag == hashes[:size] and torch.equal(partial, path[:, :size])
                for k, v in logs.items():
                    assert torch.equal(v[:, :size], signal[k])
        logs.update(votes)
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
    scheme = scheme or Trust()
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
