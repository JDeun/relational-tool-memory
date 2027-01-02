"""Separate initial trust, evidence weighting and state carry after verification."""

import json

import torch
from rtm_repair_memodaydory_mosspeaktern import (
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
    distribution,
    examples,
    fingerprint,
    flip,
    forward,
    learned,
    mix,
    normalize,
    old,
    opening,
    prior,
    prior_work,
    rank,
    short_path,
    targets,
    tick,
    train,
    training,
    transition,
)
from rtm_repair_memodaydory_mosspeaktern import (
    Policy as Normal,
)

SEEDS = range(414101001, 414101009)


class Policy(Normal):
    name = "weak"
    power = 1
    weights = (4 / 17, 8 / 17, 5 / 17)

    def update(self, prob, evidence, power):
        relative = evidence / evidence.amax(1, keepdim=True)
        return normalize(prob * relative.pow(power))

    def trust(self, before, after, modes):
        raw = super().trust(before, after, modes)
        return (raw * 1.0e8).round() / 1.0e8

    def preference(self, r):
        return r[:, 10:11] * (r[:, N0] - r[:, N1]).sign()


def signal(r, strength):
    return torch.cat((r, torch.full_like(r[:, :1], strength)), 1)


def schedule(
    policy,
    core,
    data,
    when,
    u,
    v,
    r,
    size=20,
    neutral=False,
    reverse=False,
    previous=False,
):
    # The three alternatives share the exact same current state. They differ
    # only in the outgoing direction. Score them when the next row arrives.
    left, right = u.clone(), v.clone()
    plus, minus = v.clone(), v.clone()
    prior_weights = policy.weights[::-1] if reverse else policy.weights
    temp = 1 if previous else policy.power
    if previous:
        prior_weights = (0.125, 0.5, 0.375)
    prob = r.new_tensor(prior_weights).expand(len(r), -1).clone()
    tape = r.new_zeros(len(r), size, 11)
    book = r.new_zeros(len(r), size, 6)
    fingerprints = []
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            fingerprints.append(None)
            continue
        pre = tick(data, ids, t)
        obs = pre[-1]

        def likelihood(values, index=ids, now=obs):
            return (
                (left[index].sum(1).unsqueeze(2) * values[index] * now)
                .flatten(1)
                .sum(1)
            )

        lo = likelihood(minus)
        hi = likelihood(plus)
        evidence = torch.stack([lo, 0.5 * (lo + hi), hi], 1)
        raw = prob[ids] * evidence
        close(evidence[:, 1] if neutral else raw.sum(1), likelihood(right))
        assert float(evidence.min()) > 0
        post = policy.update(prob[ids], evidence, temp)
        prob[ids] = post
        alpha = post[:, 2] - post[:, 0]
        book[ids, t] = torch.cat([evidence, post], 1)
        tape[ids, t, :10] = r[ids]
        tape[ids, t, 10] = alpha
        args = (left[ids], right[ids])
        _, _, _, u0, w0 = transition(policy, core, *pre, signal(r[ids], -1.0), *args)
        _, _, _, u1, w1 = transition(policy, core, *pre, signal(r[ids], 1.0), *args)
        close(u0, u1)
        minus[ids], plus[ids] = w0, w1
        left[ids] = u0
        carry = torch.zeros_like(alpha) if neutral else alpha
        right[ids] = (w0 + w1) * 0.5 + carry[:, None, None, None] * ((w1 - w0) * 0.5)
        fingerprints.append(fingerprint(ids, u0, w0, w1, right[ids], post))
    return tape, book, fingerprints


def propagated(
    policy, core, data, when, prefix, u, v, r, kind="carry", size=20, witness=False
):
    left, right = u.clone(), v.clone()
    prob = prefix[:, :size].clone()
    sig = []
    log = [[] for _ in range(len(when))]
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            sig.append(None)
            continue
        pre = tick(data, ids, t)
        signal = (
            r[ids, t]
            if kind != "once"
            else torch.where((t == when[ids] + 1)[:, None], r[ids, t], 0.0)
        )
        ans, _, rho, l, w = transition(
            policy, core, *pre, signal, left[ids], right[ids]
        )
        prob[ids, t] = ans
        left[ids], right[ids] = l, w
        sig.append(fingerprint(ids, l, w, signal, ans))
        if witness:
            for j, i in enumerate(ids):
                log[int(i)].append([float(rho[j]), l[j].tolist(), w[j].tolist()])
    return prob, sig, log


def transient(policy, core, data, when, prefix, u, v, r):
    left, right = u.clone(), v.clone()
    prob = prefix.clone()
    for t in range(20):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        pre = tick(data, ids, t)
        ans, _, _, l, w = transition(
            policy, core, *pre, r[ids, t], left[ids], right[ids]
        )
        if t < 19:
            _, mask, tab, obs = tick(data, ids, t + 1)
            out = l.sum(1).unsqueeze(2) * w * obs
            prob[ids, t + 1] = arena.base.answers(
                out / out.flatten(1).sum(1)[:, None, None, None], mask, tab
            )
        fresh = ids[when[ids] == t - 1]
        prob[fresh, t] = ans[when[ids] == t - 1]
        left[ids], right[ids] = arena.step(
            data, t, ids, core, left[ids], right[ids], False
        )[:2]
    return prob


def dense_path(policy, core, data, when, prefix, joint, r, project=False, single=False):
    joint = joint.clone()
    estimate = prefix.clone()
    if single:
        joint = (
            data[0][:, None]
            * joint.new_tensor(arena.base.MASS)[None, :, None, None, None]
        )
    for t in range(20):
        ids = torch.arange(len(r)) if single else (when < t).nonzero().flatten()
        if not len(ids):
            continue
        trust = torch.where((when[ids] < t)[:, None], r[ids, t], 0.0)
        value, _, _, nxt = transition(
            policy, core, *tick(data, ids, t), trust, joint=joint[ids]
        )
        estimate[ids, t] = value
        if project:
            nxt = nxt.sum(3).unsqueeze(3) * arena.norm(nxt.sum(1), 2)[:, None]
        joint[ids] = nxt
    return estimate


def separated(policy, core, data, when, prefix, left, right, mass, r):
    u, v, weights = left.clone(), right.clone(), mass.clone()
    output = prefix.clone()
    for t in range(20):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        idx = ids.repeat_interleave(6)
        val, z, _, l, w = transition(
            policy,
            core,
            *tick(data, idx, t),
            r[idx, t],
            u[ids].flatten(0, 1),
            v[ids].flatten(0, 1),
        )
        u[ids], v[ids] = l.unflatten(0, (-1, 6)), w.unflatten(0, (-1, 6))
        weights[ids] = normalize(weights[ids] * z.view(-1, 6))
        output[ids, t] = (weights[ids, :, None] * val.view(-1, 6, 4)).sum(1)
    return output


def revise(policy, data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))

    def build(history, diagnose=False):
        start = prior(history, coef)
        bundle = opening(data, core, start, when)
        prefix, b, q, l, v, u, w, _mixed, _whole = bundle
        modes = distribution(l, v)
        r = policy.trust(b, q, modes)
        assert r.shape == (len(calls), 10) and r.min() >= 0 and r.max() <= 1.0 + 1e-10
        dynamic, book, aux = schedule(policy, core, data, when, u, w, r)
        path, hashes, tape = propagated(
            policy, core, data, when, prefix, u, w, dynamic, witness=diagnose
        )
        return path, hashes, r, tape, bundle, start, dynamic, book, aux

    path, h, raw, tape, bundle, start, r, book, aux = build(public, True)
    prefix, b, q, l, v, u, w, mixed, whole = bundle
    zero = torch.zeros_like(r)
    early = policy.trust(b, b, distribution(l, v))
    conditioned = schedule(policy, core, data, when, u, w, early)[0]
    reversed_r = schedule(policy, core, data, when, u, w, 1 - raw)[0]
    swapped = schedule(policy, core, data, when, u, w, raw.flip(1))[0]
    mirror = schedule(policy, core, data, when, u, w, raw, reverse=True)[0]
    old_signal = schedule(policy, core, data, when, u, w, raw, previous=True)[0]
    from_d = schedule(policy, core, data, when, u, w, raw, neutral=True)[0]
    opposite = r.clone()
    opposite[..., 10].neg_()

    def fixed(amount):
        return signal(raw, amount)[:, None].expand_as(r)

    def small(trust, kind="carry"):
        return propagated(policy, core, data, when, prefix, u, w, trust, kind)[0]

    def full(table, trust, **kw):
        return dense_path(policy, core, data, when, prefix, table, trust, **kw)

    def check(x, y):
        errors.append(close(x, y))

    prod = u.unsqueeze(3) * w.unsqueeze(1)
    pred.update(
        updated=path,
        neutral=small(zero),
        reverse_trust=small(reversed_r),
        swap_trust=small(swapped),
        old_signal=small(old_signal),
        apply_reverse=small(opposite),
        initial_strength=small(fixed(policy.weights[2] - policy.weights[0])),
        uniform_signal=small(from_d),
        uniform_output=transient(policy, core, data, when, prefix, u, w, from_d),
        quarter=small(fixed(0.25)),
        hard_order=small(fixed(1.0)),
        oppose=small(fixed(-1.0)),
        pre_trust=small(conditioned),
        once=small(r, "once"),
        output_gate=transient(policy, core, data, when, prefix, u, w, r),
        updated_external=full(prod, r, project=True),
        full_gate=full(whole, r),
        full_neutral=full(whole, zero),
        mixture_gate=full(mixed, r),
        mixture_neutral=full(mixed, zero),
        from_product=full(prod, r),
        product_neutral=full(prod, zero),
        single_gate=full(prod, r, single=True),
        single_neutral=full(prod, zero, single=True),
        split_gate=separated(policy, core, data, when, prefix, l, v, q, r),
    )
    check(mirror[..., 10], -reversed_r[..., 10])
    check(small(mirror), pred["reverse_trust"])
    check(pred["memory"], pred["neutral"])
    check(pred["adjust"], pred["single_neutral"])
    check(pred["disabled"], separated(policy, core, data, when, prefix, l, v, q, zero))
    check(path, pred["updated_external"])
    check(pred["neutral"], small(torch.full_like(r, 0.5)))
    check(pred["neutral"], full(prod, zero, project=True))
    check(path[index, when + 1], pred["neutral"][index, when + 1])
    check(path[index, when + 2], pred["output_gate"][index, when + 2])
    for name in (
        "once",
        "from_product",
        "initial_strength",
        "uniform_signal",
        "uniform_output",
    ):
        check(path[index, when + 2], pred[name][index, when + 2])
    for role, name in (("P", "moment"), ("Q", "previous_full")):
        pred[name] = prior_work.execute(
            prior_work.Revision(), data, core, start, calls, 4, route=role
        )[0][0]
    check(pred["previous_full"], pred["full_neutral"])
    # Truncation never opens a later row. The prefix before confirmation is
    # separately checked against the live reader in study.
    for size in range(1, 21):
        cut = arena.cut(data, index, size)
        fresh, marks, keys = schedule(policy, core, cut, when, u, w, raw, size)
        assert (
            torch.equal(fresh, r[:, :size])
            and torch.equal(marks, book[:, :size])
            and keys == aux[:size]
        )
        val, sig, _ = propagated(
            policy, core, cut, when, prefix, u, w, fresh, size=size
        )
        assert sig == h[:size] and torch.equal(val, path[:, :size])
    log = {
        "power": policy.power,
        "weights": list(policy.weights),
        "before": b.tolist(),
        "after": q.tolist(),
        "r": raw.tolist(),
        "pre": early.tolist(),
        "calibration": book.tolist(),
        "aux": aux,
        "controls": {
            k: x[..., 10].tolist()
            for k, x in (
                ("old_signal", old_signal),
                ("uniform_signal", from_d),
                ("mirror", mirror),
                ("pre_trust", conditioned),
                ("reverse_trust", reversed_r),
                ("swap_trust", swapped),
            )
        },
        "init": start[1].tolist(),
        "wiring": distribution(l, v).tolist(),
        "ledger": tape,
        "hashes": h,
        "obs": data[3].tolist(),
        "base": data[7].tolist(),
        "signs": data[1][:, :, 40].tolist(),
        "mask": data[4].int().tolist(),
        "tables": data[5].tolist(),
        "p0": data[0].tolist(),
    }

    def restore(records):
        clean = [flip(item[0], item[1]) for item in records]
        corrected, states, trust, _, new, _, dynamic, posterior, proof = build(clean)
        original, _before, after, _, _, left, right, _, _ = new
        check(
            corrected,
            dense_path(
                policy,
                core,
                data,
                when,
                original,
                left.unsqueeze(3) * right.unsqueeze(1),
                dynamic,
                project=True,
            ),
        )
        for records0, out, sig, expected, ident, table in (
            (public, path, h, raw, aux, book),
            (clean, corrected, states, trust, proof, posterior),
        ):
            repeated, hashes, score, _, _, _, _, again, keys = build(records0)
            assert keys == ident and torch.equal(again, table)
            assert (
                sig == hashes
                and torch.equal(repeated, out)
                and torch.equal(score, expected)
            )
        log.update(
            corrected=states,
            repair_aux=proof,
            repair_calibration=posterior.tolist(),
            repair_trust=trust.tolist(),
            repair_q=after.tolist(),
        )
        return corrected

    return log, restore


@torch.no_grad()
def study(seeds, method=None):
    policy = method or Policy()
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
    pred["pooled"] = old.full.explicit(data, core)[0]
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
    pred["short_fit"] = short_path(x, extra["short_fit"])

    public = [r[0] for r in records]
    assert max(errors) < 1.0e-10
    action = forward(data, core, coef, public, calls, design, pred, errors, options)
    assert torch.equal(torch.stack(reader.trace, 1), pred["memory"])
    log, repair = revise(policy, data, core, public, calls, coef, pred, errors)
    for value in pred.values():
        rank(value)
    trust = x[..., 10].tolist()
    details, states = action(records)
    pred["repair_updated"] = repair(records)
    rank(pred["repair_updated"])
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
        method=policy.name, log=log, clock=certificate, signals=signals, paths=paths
    )
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
