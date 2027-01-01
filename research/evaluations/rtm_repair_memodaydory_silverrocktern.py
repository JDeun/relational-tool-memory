"""Re-estimate which historical explanation to reuse from subsequent observations."""

import json

import rtm_repair_memodaydory_firhavenlark as base
import rtm_repair_memodaydory_ivybluffwren as ivy
import rtm_repair_memodaydory_mistcedarwren as prior_work
import rtm_repair_memodaydory_northgroveauk as gain
import rtm_repair_memodaydory_oceanwillowtern as ocean
import rtm_repair_memodaydory_ridgeashkite as ridge
import torch
from rtm_repair_memodaydory_firhavenlark import (
    acquire,
    close,
    compose,
    distribution,
    divide,
    opening,
    tick,
    transition,
)
from rtm_repair_memodaydory_hawthornbaykite import fingerprint, flip, normalize
from rtm_repair_memodaydory_sandbirchauk import (
    Conditional,
    Projection,
    Shared,
    a,
    agree,
    archive,
    arena,
    blocks,
    counts,
    examples,
    forward,
    learned,
    mix,
    old,
    prior,
    rank,
    short_path,
    targets,
    train,
    training,
)

SEEDS = range(416501001, 416501009)


class Policy(base.Policy):
    name = "online"


def signal(weights, modes):
    p = weights[:, 1:]
    delta = p.sum(1, keepdim=True)
    dist = torch.where(delta > 0, divide(p, delta), torch.full_like(p, 1 / 6))
    return compose((dist[:, :, None] * modes).sum(1), 0.1 * delta.clamp_max(1.0))


def schedule(policy, core, data, when, u, v, modes, q, size=20, neutral=False):
    left, right = u.clone(), v.clone()
    off, anchor = v.clone(), v.clone()
    weights = torch.cat((torch.full_like(q[:, :1], 0.75), 0.25 * q), 1)
    tape = u.new_zeros((len(u), size, 12))
    book = u.new_zeros((len(u), size, 14))
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        pre = tick(data, ids, t)
        prior = weights[ids]
        templates = modes[ids]
        obs = pre[-1] * left[ids].sum(1).unsqueeze(2)

        def integral(w, obs=obs):
            return (obs * w).flatten(1).sum(1, keepdim=True)

        z = integral(right[ids])
        evidence = torch.ones_like(prior)
        later = t > when[ids] + 1
        if later.any():
            null = integral(off[ids])
            marginal = obs.sum((1, 3))
            utility = (marginal[:, None, :] * templates).sum(2)
            others = integral(anchor[ids]) + 0.1 * (utility - utility[:, :1])
            evidence[later] = torch.cat((null, others), 1)[later]
            assert evidence.min() >= -1e-12
            evidence = evidence.clamp_min(0.0)
            expected = null if neutral else (evidence * prior).sum(1, keepdim=True)
            close(expected[later], z[later])
        post = normalize(evidence * prior)
        weights[ids] = post
        proposal = signal(post, templates)
        tape[ids, t] = proposal
        book[ids, t] = torch.cat((evidence, post), 1)
        args = (left[ids], right[ids])
        _, _, _, l0, w0 = transition(
            policy, core, *pre, torch.zeros_like(proposal), *args
        )
        _, _, _, l1, w1 = transition(
            policy, core, *pre, compose(templates[:, 0], 0.1), *args
        )
        close(l0, l1)
        off[ids], anchor[ids] = w0, w1
        left[ids] = l0
        if neutral:
            right[ids] = w0
        else:
            share = post[:, :1, None, None]
            delta = (proposal[:, :10] - templates[:, 0])[:, None, :, None]
            right[ids] = share * w0 + (1 - share) * (w1 + 0.1 * delta)
    return tape, book


def compare_controls(policy, core, data, when, b, q, modes, u, w, r, book):
    add = {}

    def broadcast(vec):
        return vec[:, None].expand_as(r).clone()

    def constant(m):
        value = r.clone()
        value[:, :, :10] = m[:, None, :]
        return value

    add["local"] = r.clone()
    add["local"][:, :, 11] = 1.0
    add["swap_trust"] = r.clone()
    add["swap_trust"][:, :, :10] = r[:, :, :10].flip(2)
    add["fixed_bridge"] = broadcast(base.Policy().trust(b, q, modes))
    add["gained"] = broadcast(gain.Policy().trust(b, q, modes))
    add["pre_trust"] = constant((b[:, :, None] * modes).sum(1))
    add["fixed_target"] = constant(add["fixed_bridge"][:, 0, :10])
    add["fixed_amount"] = r.clone()
    add["fixed_amount"][:, :, 10] = 0.025
    add["clean_gate"] = constant(modes[:, 0])
    later = book[:, :, 8:]
    normal = later.sum(2, keepdim=True)
    tail = later[:, :, 1:].sum(2, keepdim=True)
    cond = torch.where(
        tail > 0, divide(later[:, :, 1:], tail), torch.full_like(later[:, :, 1:], 0.2)
    )
    damaged = (cond[:, :, :, None] * modes[:, None, 1:, :]).sum(2)
    a = divide(later[:, :, :1], normal)
    add["damage_gate"] = r.clone()
    add["damage_gate"][:, :, :10] = damaged
    add["reverse_trust"] = r.clone()
    add["reverse_trust"][:, :, :10] = (1 - a) * modes[:, None, 0] + a * damaged
    add["neutral_signal"], external = schedule(
        policy, core, data, when, u, w, modes, q, neutral=True
    )
    return add, external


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
        prefix, _b, q, l, v, u, w, _mixed, _whole = bundle
        modes = distribution(l, v)
        r, book = schedule(policy, core, data, when, u, w, modes, q)
        assert (
            r.shape == (len(calls), 20, 12) and r.min() >= 0 and r.max() <= 1.0 + 1e-10
        )
        path, hashes, tape = propagated(
            policy, core, data, when, prefix, u, w, r, witness=diagnose
        )
        return path, hashes, r, tape, bundle, start, book

    path, h, r, tape, bundle, start, book = build(public, True)
    prefix, b, q, l, v, u, w, mixed, whole = bundle
    zero = torch.zeros_like(r)

    def small(trust, kind="carry"):
        return propagated(policy, core, data, when, prefix, u, w, trust, kind)[0]

    def full(table, trust, **kw):
        return dense_path(policy, core, data, when, prefix, table, trust, **kw)

    def check(x, y):
        errors.append(close(x, y))

    prod = u.unsqueeze(3) * w.unsqueeze(1)
    modes = distribution(l, v)
    arms, other_book = compare_controls(
        policy, core, data, when, b, q, modes, u, w, r, book
    )
    for k, series in arms.items():
        pred[k] = small(series)
    check(pred["local"], full(prod, arms["local"], project=True))
    pred["neutral_output"] = transient(
        policy, core, data, when, prefix, u, w, arms["neutral_signal"]
    )
    for name, earlier in (
        ("weak", ivy.Policy()),
        ("fast", ocean.Policy()),
        ("sharp", ridge.Policy()),
    ):
        oldscore = earlier.trust(b, q, modes)
        tape0 = ivy.schedule(earlier, core, data, when, u, w, oldscore)[0]
        pred[name] = ivy.propagated(earlier, core, data, when, prefix, u, w, tape0)[0]
    pred.update(
        updated=path,
        neutral=small(zero),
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
    check(pred["memory"], pred["neutral"])
    check(pred["adjust"], pred["single_neutral"])
    check(pred["disabled"], separated(policy, core, data, when, prefix, l, v, q, zero))
    check(path, pred["updated_external"])
    for key in (
        "fixed_bridge",
        "fixed_target",
        "fixed_amount",
        "neutral_signal",
        "neutral_output",
    ):
        check(path[index, when + 2], pred[key][index, when + 2])
    check(pred["neutral"], full(prod, zero, project=True))
    check(path[index, when + 1], pred["neutral"][index, when + 1])
    check(path[index, when + 2], pred["output_gate"][index, when + 2])
    for name in ("once", "from_product"):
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
        partial, post = schedule(policy, core, cut, when, u, w, modes, q, size)
        assert torch.equal(partial, r[:, :size]) and torch.equal(post, book[:, :size])
        val, sig, _ = propagated(
            policy, core, cut, when, prefix, u, w, partial, size=size
        )
        assert sig == h[:size] and torch.equal(val, path[:, :size])
    log = {
        "before": b.tolist(),
        "after": q.tolist(),
        "r": r[index, when + 1].tolist(),
        "pre": arms["pre_trust"][index, when + 1].tolist(),
        "dynamic": r.tolist(),
        "book": book.tolist(),
        "neutral_book": other_book.tolist(),
        "common_signal": arms["neutral_signal"].tolist(),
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
        corrected, states, trust, _, new, _, after_book = build(clean)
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
                trust,
                project=True,
            ),
        )
        for records0, out, sig, expected in (
            (public, path, h, (r, book)),
            (clean, corrected, states, (trust, after_book)),
        ):
            repeated, hashes, score, _, _, _, witness = build(records0)
            assert (
                sig == hashes
                and torch.equal(repeated, out)
                and torch.equal(score, expected[0])
                and torch.equal(witness, expected[1])
            )
        log.update(
            corrected=states,
            repair_trust=trust[index, when + 1].tolist(),
            repair_book=after_book.tolist(),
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
