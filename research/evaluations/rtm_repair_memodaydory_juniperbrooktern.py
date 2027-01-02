"""Preserve both current marginals and condition only their association."""

import json

import rtm_repair_memodaydory_aldermistkite as old_c
import rtm_repair_memodaydory_birchmistloon as low
import rtm_repair_memodaydory_ferncreekibis as smooth
import rtm_repair_memodaydory_firhavenlark as base
import rtm_repair_memodaydory_frostashplover as before
import rtm_repair_memodaydory_greenmistauk as old_b
import rtm_repair_memodaydory_mistcedarwren as prior_work
import rtm_repair_memodaydory_northgroveauk as gain
import rtm_repair_memodaydory_saffronlakewren as old_a
import rtm_repair_memodaydory_silverrocktern as dynamic
import rtm_repair_memodaydory_tundrasageswift as residual
import rtm_repair_memodaydory_willowfieldkite as hard
import torch
from rtm_repair_memodaydory_birchmistloon import direction
from rtm_repair_memodaydory_firhavenlark import (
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
    divide,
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
    rank,
    reset,
    short_path,
    targets,
    tick,
    train,
    training,
)

SEEDS = range(424101001, 424101009)


def live_quantile464(mass, joint, coeff, sign):
    # Separate two bit allocations for each state. Rank the verified wire residual.
    total = mass.sum(2, keepdim=True)
    prop = divide(mass, total)
    weight = torch.where(total > 0, divide(joint.sum(3), total), 0.1)
    keys = (coeff * 1.0e8).round() * sign.sign()
    high = ((keys[:, :, :, None] < keys[:, :, None, :]) * weight[:, :, None, :]).sum(3)
    low = ((keys[:, :, :, None] > keys[:, :, None, :]) * weight[:, :, None, :]).sum(3)
    tied = ((keys[:, :, :, None] == keys[:, :, None, :]) * weight[:, :, None, :]).sum(3)

    # Use each tail directly, avoiding cancellation in rare-bit allocations.
    def tail(p, used):
        share = divide((p - used).clamp_min(0.0), tied).clamp_max(1.0)
        dest = weight * share
        norm = dest.sum(2, keepdim=True)
        return torch.where((p > 1.0e-12) & (norm > 0.0), divide(dest, norm), weight)

    pair = torch.stack((tail(prop[:, :, :1], high), tail(prop[:, :, 1:], low)), 3)
    common = weight[:, :, :, None]
    result = common + sign.abs().unsqueeze(3) * (pair - common)
    close(result.sum(2), torch.ones_like(mass))
    close((result * mass[:, :, None, :]).sum(3), total * weight)
    return result


def live_update464(after, v, f, r, policy, fixed=None):
    # First apply the complete neutral transition, then update only the association.
    eps = 0.025 * r[:, -1, None, None, None]
    coeff = r[:, 10:30].reshape(len(r), 2, 10)
    sign = r[:, -2, None, None]
    if v is None:
        edge = f[..., None, None]
        basis = after * (1.0 - edge) + (after * edge).flip(-1)
        state = basis.sum(3)
        standard = 0.9 * basis + 0.05 * (basis[:, :, :, N0, :] + basis[:, :, :, N1, :])
        goal = (
            policy.post(state.sum(1), standard.sum(1), coeff, sign)
            if fixed is None
            else fixed
        )
        val = standard + eps[:, None] * (state.unsqueeze(3) * goal[:, None] - standard)
        return val, goal
    edge = f[..., None].expand(-1, -1, -1, 2)
    state, wire = arena.state.transport(after, v, edge)
    standard = 0.9 * wire + 0.05 * (wire[:, :, N0, :] + wire[:, :, N1, :])
    mass = state.sum(1)
    goal = (
        policy.post(mass, standard * mass[:, :, None, :], coeff, sign)
        if fixed is None
        else fixed
    )
    val = standard + eps * (goal - standard)
    return state, val, goal


def transition(
    policy, core, s, mask, table, obs, r, l=None, v=None, joint=None, fixed=None
):
    dense = joint is not None
    if dense:
        l = joint.sum(3)
        mass = joint * obs[:, None]
        z = mass.flatten(1).sum(1)
        post = mass / z[:, None, None, None, None]
        raw = post.sum(1)
        now = post.sum((2, 3, 4))
    else:
        post, v, z = arena.state.compact_step(l, v, obs)
        raw = post.sum(1).unsqueeze(2) * v
        now = post.sum((2, 3))
    assert z.min() > 0
    ans = arena.base.answers(raw, mask, table)
    old = l.sum((2, 3))
    features = torch.stack(
        [torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)],
        1,
    )
    scale, lag, fade = l.new_tensor(core[:3]).sigmoid() * l.new_tensor([0.8, 0.8, 0.5])
    rho = fade * (features @ l.new_tensor(core[3:])).sigmoid()
    assert rho.min() >= 0 and rho.max() <= 0.5
    after = reset(post, rho)
    f = arena.base.switches(l, scale, lag, s)
    if dense:
        nxt, _ = live_update464(after, None, f, r, policy, fixed)
        return ans, z, rho, nxt
    u, w, target = live_update464(after, v, f, r, policy, fixed)
    return ans, z, rho, u, w, target


def broadcast(r, size):
    return r[:, None, :].expand(-1, size, -1).clone()


class Policy(residual.Policy):
    name = "live_quantile"
    post = staticmethod(live_quantile464)

    def trust(self, q, l, v):
        r = super().trust(q, l, v)
        # The previous transition measures strength in units of .025.
        r[:, -1] = 4.0
        return r

    def schedule(self, core, data, when, u, w, r, size):
        return broadcast(r, size), {}

    def controls(self, core, data, when, u, w, r, small, full, pred):
        pass


def directed(r, gain):
    val = r.clone()
    val[..., -2] *= gain
    return val


def propagated(
    policy,
    core,
    data,
    when,
    prefix,
    u,
    v,
    r,
    kind="carry",
    size=20,
    witness=False,
    capture=None,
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
            else directed(r[ids, t], (t == when[ids] + 1).to(r.dtype))
        )
        ans, _, rho, l, w, target = transition(
            policy, core, *pre, signal, left[ids], right[ids]
        )
        if capture is not None:
            capture[ids, t] = target
        prob[ids, t] = ans
        left[ids], right[ids] = l, w
        sig.append(fingerprint(ids, l, w, signal, ans, target))
        if witness:
            for j, i in enumerate(ids):
                log[int(i)].append([float(rho[j]), l[j].tolist(), w[j].tolist()])
    return prob, sig, log


def transient(policy, core, data, when, prefix, u, v, r, neutral=False):
    left, right = u.clone(), v.clone()
    prob = prefix.clone()
    for t in range(20):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        pre = tick(data, ids, t)
        ans, _, _, l, w, _ = transition(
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
        left[ids], right[ids] = transition(
            policy,
            core,
            *pre,
            torch.zeros_like(r[ids, t]) if neutral else direction(r[ids, t], 0.0),
            left[ids],
            right[ids],
        )[3:5]
    return prob


def dense_path(
    policy,
    core,
    data,
    when,
    prefix,
    joint,
    r,
    project=False,
    single=False,
    capture=None,
):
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
            policy,
            core,
            *tick(data, ids, t),
            trust,
            joint=joint[ids],
            fixed=None if capture is None else capture[ids, t],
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
        val, z, _, l, w, _ = transition(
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
    capture = data[0].new_zeros((len(when), 20, 2, 10, 2))

    def build(history, diagnose=False):
        start = prior(history, coef)
        bundle = opening(data, core, start, when)
        prefix, _b, q, l, v, u, w, _mixed, _whole = bundle
        r = policy.trust(q, l, v)
        close(r[:, :10], (q[:, :, None] * distribution(l, v)).sum(1))
        schedule, info = policy.schedule(core, data, when, u, w, r, 20)
        path, hashes, tape = propagated(
            policy,
            core,
            data,
            when,
            prefix,
            u,
            w,
            schedule,
            witness=diagnose,
            capture=capture if diagnose else None,
        )
        return path, hashes, r, tape, bundle, start, schedule, info

    path, h, r, tape, bundle, start, schedule, info = build(public, True)
    prefix, b, q, l, v, u, w, mixed, whole = bundle
    zero = torch.zeros_like(schedule)
    common = directed(schedule, 0.0)
    conditioned = policy.trust(b, l, v)
    conditioned[:, :10] = r[:, :10]

    def small(trust, kind="carry"):
        return propagated(policy, core, data, when, prefix, u, w, trust, kind)[0]

    def full(table, trust, **kw):
        return dense_path(policy, core, data, when, prefix, table, trust, **kw)

    def check(x, y):
        errors.append(close(x, y))

    prod = u.unsqueeze(3) * w.unsqueeze(1)
    modes = distribution(l, v)
    rev = directed(schedule, -1.0)
    swap = schedule.clone()
    swap[:, :, 10:-2] = r[:, None, 10:-2].reshape(len(r), 1, -1, 10).flip(3).flatten(2)
    early = schedule.clone()
    early[:, :, 10:-2] = conditioned[:, None, 10:-2]
    pred.update(
        common=small(common),
        single_common=full(prod, common, single=True),
        full_common=full(whole, common),
        split_common=separated(policy, core, data, when, prefix, l, v, q, common),
        single_given=full(prod, schedule, single=True, capture=capture),
        full_given=full(whole, schedule, capture=capture),
    )
    policy.controls(core, data, when, u, w, r, small, full, pred)
    for name, earlier in {
        "centered": low.Policy(),
        "ordered": residual.order.Policy(),
        "residual": residual.Policy(),
    }.items():
        rr = earlier.trust(q, l, v)
        pred[name] = low.propagated(earlier, core, data, when, prefix, u, w, rr)[0]
    for code, earlier in {
        "before_fixed": before.Policy(),
        "before_soft": smooth.Policy(),
        "before_choice": hard.Policy(),
    }.items():
        decisions = earlier.schedule(
            core, data, when, u, w, earlier.trust(q, l, v), 20
        )[0]
        pred[code] = before.propagated(
            earlier, core, data, when, prefix, u, w, decisions
        )[0]
    for key, rule in (
        ("past_median", old_a.Policy()),
        ("past_quantile", old_b.Policy()),
        ("past_choice", old_c.Policy()),
    ):
        sequence = rule.schedule(core, data, when, u, w, rule.trust(q, l, v), 20)[0]
        pred[key] = old_a.propagated(rule, core, data, when, prefix, u, w, sequence)[0]
    old_policy = base.Policy()
    previous = old_policy.trust(b, q, modes)
    pred["low_common"] = base.propagated(
        old_policy, core, data, when, prefix, u, w, previous
    )[0]
    pred["local"] = base.propagated(
        old_policy, core, data, when, prefix, u, w, base.compose(r[:, :10], 0.025, True)
    )[0]
    pred["gained"] = base.propagated(
        old_policy, core, data, when, prefix, u, w, gain.Policy().trust(b, q, modes)
    )[0]
    live = dynamic.Policy()
    scores = dynamic.schedule(live, core, data, when, u, w, modes, q)[0]
    pred["online"] = dynamic.propagated(live, core, data, when, prefix, u, w, scores)[0]
    pred.update(
        updated=path,
        neutral=small(zero),
        reverse_trust=small(rev),
        swap_trust=small(swap),
        pre_trust=small(early),
        once=small(schedule, "once"),
        output_gate=transient(policy, core, data, when, prefix, u, w, schedule),
        output_d=transient(policy, core, data, when, prefix, u, w, schedule, True),
        updated_external=full(prod, schedule, project=True),
        full_gate=full(whole, schedule),
        full_neutral=full(whole, zero),
        mixture_gate=full(mixed, schedule),
        mixture_neutral=full(mixed, zero),
        from_product=full(prod, schedule),
        product_neutral=full(prod, zero),
        single_gate=full(prod, schedule, single=True),
        single_neutral=full(prod, zero, single=True),
        split_gate=separated(policy, core, data, when, prefix, l, v, q, schedule),
    )
    check(pred["memory"], pred["neutral"])
    check(pred["adjust"], pred["single_neutral"])
    check(pred["disabled"], separated(policy, core, data, when, prefix, l, v, q, zero))
    check(path, pred["updated_external"])
    check(pred["common"], full(prod, common, project=True))
    check(pred["neutral"], full(prod, zero, project=True))
    check(path[index, when + 1], pred["neutral"][index, when + 1])
    check(path[index, when + 2], pred["output_gate"][index, when + 2])
    for name in ("once", "from_product", "output_d"):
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
        live, proof = policy.schedule(core, cut, when, u, w, r, size)
        assert torch.equal(live, schedule[:, :size])
        for key in info:
            assert torch.equal(proof[key], info[key][:, :size])
        val, sig, _ = propagated(policy, core, cut, when, prefix, u, w, live, size=size)
        assert sig == h[:size] and torch.equal(val, path[:, :size])
    log = {
        "timing": schedule[:, :, -2:].tolist(),
        "signals": {k: v.tolist() for k, v in info.items()},
        "before": b.tolist(),
        "after": q.tolist(),
        "r": r.tolist(),
        "pre": conditioned.tolist(),
        "init": start[1].tolist(),
        "wiring": distribution(l, v).tolist(),
        "ledger": tape,
        "hashes": h,
        "assigned": capture.tolist(),
        "obs": data[3].tolist(),
        "base": data[7].tolist(),
        "signs": data[1][:, :, 40].tolist(),
        "mask": data[4].int().tolist(),
        "tables": data[5].tolist(),
        "p0": data[0].tolist(),
    }

    def restore(records):
        clean = [flip(item[0], item[1]) for item in records]
        corrected, states, trust, _, new, _, rates, evidence = build(clean)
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
                rates,
                project=True,
            ),
        )
        for records0, out, sig, expected, motion, trace in (
            (public, path, h, r, schedule, info),
            (clean, corrected, states, trust, rates, evidence),
        ):
            repeated, hashes, score, _, _, _, again, probes = build(records0)
            assert (
                sig == hashes
                and torch.equal(repeated, out)
                and torch.equal(score, expected)
                and torch.equal(motion, again)
            )
            for key in trace:
                assert torch.equal(probes[key], trace[key])
        log.update(
            corrected=states, repair_trust=trust.tolist(), repair_q=after.tolist()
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
