"""Route only the mass gained from the observed check."""

import json

import rtm_repair_memodaydory_firhavenlark as base
import rtm_repair_memodaydory_ivybluffwren as ivy
import rtm_repair_memodaydory_mistcedarwren as prior_work
import rtm_repair_memodaydory_oceanwillowtern as ocean
import rtm_repair_memodaydory_ridgeashkite as ridge
import torch
from rtm_repair_memodaydory_firhavenlark import (
    acquire,
    close,
    compose,
    dense_path,
    distribution,
    divide,
    opening,
    propagated,
    separated,
    transient,
)
from rtm_repair_memodaydory_hawthornbaykite import flip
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

SEEDS = range(416301001, 416301009)


class Policy(base.Policy):
    name = "gain"

    def trust(self, before, after, modes):
        gain = (after - before).clamp_min(0.0)
        amount = gain.sum(1, keepdim=True)
        useful = amount > 1.0e-12
        weights = torch.where(useful, divide(gain, amount), after)
        movement = torch.where(useful, amount, 0.0).clamp_max(1.0) * 0.1
        return compose((weights[:, :, None] * modes).sum(1), movement)


def revise(policy, data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))

    def build(history, diagnose=False):
        start = prior(history, coef)
        bundle = opening(data, core, start, when)
        prefix, b, q, l, v, u, w, _mixed, _whole = bundle
        modes = distribution(l, v)
        r = policy.trust(b, q, modes)
        assert r.shape == (len(calls), 12) and r.min() >= 0 and r.max() <= 1.0 + 1e-10
        path, hashes, tape = propagated(
            policy, core, data, when, prefix, u, w, r, witness=diagnose
        )
        return path, hashes, r, tape, bundle, start

    path, h, r, tape, bundle, start = build(public, True)
    prefix, b, q, l, v, u, w, mixed, whole = bundle
    zero = torch.zeros_like(r)
    conditioned = compose((b[:, :, None] * distribution(l, v)).sum(1), r[:, 10])

    def small(trust, kind="carry"):
        return propagated(policy, core, data, when, prefix, u, w, trust, kind)[0]

    def full(table, trust, **kw):
        return dense_path(policy, core, data, when, prefix, table, trust, **kw)

    def check(x, y):
        errors.append(close(x, y))

    prod = u.unsqueeze(3) * w.unsqueeze(1)
    modes = distribution(l, v)
    a = q[:, :1]
    clean = modes[:, 0]
    tail = q[:, 1:].sum(1, keepdim=True)
    damage = torch.where(
        tail > 0,
        divide((q[:, 1:, None] * modes[:, 1:]).sum(1), tail),
        modes[:, 1:].mean(1),
    )
    rev = compose((1 - a) * clean + a * damage, r[:, 10])
    swap = compose(r[:, :10].flip(1), r[:, 10])
    local = compose(r[:, :10], r[:, 10], True)
    pred.update(
        local=small(local),
        clean_gate=small(compose(clean, r[:, 10])),
        damage_gate=small(compose(damage, r[:, 10])),
    )
    down = Policy().trust(q, b, modes)
    full_score = base.Policy().trust(b, q, modes)
    pred.update(
        fixed_bridge=small(full_score),
        decline=small(compose(down[:, :10], r[:, 10])),
        all_posterior=small(compose(full_score[:, :10], r[:, 10])),
    )
    check(pred["local"], full(prod, local, project=True))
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
        reverse_trust=small(rev),
        swap_trust=small(swap),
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
    check(pred["memory"], pred["neutral"])
    check(pred["adjust"], pred["single_neutral"])
    check(pred["disabled"], separated(policy, core, data, when, prefix, l, v, q, zero))
    check(path, pred["updated_external"])
    check(pred["neutral"], small(compose(clean, 0.0)))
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
        val, sig, _ = propagated(policy, core, cut, when, prefix, u, w, r, size=size)
        assert sig == h[:size] and torch.equal(val, path[:, :size])
    log = {
        "before": b.tolist(),
        "after": q.tolist(),
        "r": r.tolist(),
        "pre": conditioned.tolist(),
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
        corrected, states, trust, _, new, _ = build(clean)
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
            (public, path, h, r),
            (clean, corrected, states, trust),
        ):
            repeated, hashes, score, _, _, _ = build(records0)
            assert (
                sig == hashes
                and torch.equal(repeated, out)
                and torch.equal(score, expected)
            )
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
