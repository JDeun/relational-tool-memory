"""Condition mode-wiring memory on the same learned readout used by direct calculation."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_alderfernshrike import (
    collect,
    mixture,
)
from rtm_repair_memodaydory_alderfernshrike import (
    stream as unweighted,
)
from rtm_repair_memodaydory_cloudberryauk import crossed
from rtm_repair_memodaydory_laurelbanktern import (
    fingerprint,
    flip,
)
from rtm_repair_memodaydory_mapleleafgannet import Four
from rtm_repair_memodaydory_maplewoodprinia import checked
from rtm_repair_memodaydory_sageharborwren import (
    ARMS,
    Conditional,
    Projection,
    Selector,
    Shared,
    a,
    acquire,
    agree,
    archive,
    blocks,
    compact,
    counts,
    examples,
    forward,
    learned,
    mix,
    old,
    prefix,
    prior,
    rank,
    scores,
    short_path,
    targets,
    train,
    training,
)

SEEDS = range(394101001, 394101009)


def describe(left, post, raw, z, wire, g, mask, tab, joint):
    # Read one mode at a time. Avoid storing a modes x wiring tensor in the compressed calculation.
    now = post.sum((2, 3))
    prev = left.sum((2, 3))
    avg = raw[..., 1] / raw.sum(-1).clamp_min(1.0e-100)
    signs = []
    power = []
    answers = []
    for c in range(9):
        link = (
            joint[:, c] if joint is not None else post[:, c, :, None, :] * wire[:, g[c]]
        )
        m = link.sum(-1)
        delta = link[..., 1] / m.clamp_min(1.0e-100) - avg
        signs.append((m * delta * (2 * avg - 1)).sum((1, 2)))
        power.append((m * delta.square()).sum((1, 2)))
        read = link[:, 0] + torch.where(
            mask[..., None], link[:, 1].flip(-1), link[:, 1]
        )
        answers.append((read.flatten(1)[:, None] @ tab).squeeze(1))
    denom = now.clamp_min(1.0e-100)
    signed = torch.stack(signs, 1) / denom
    contrast = torch.stack(power, 1) / denom
    mass = torch.stack(answers, 1)
    cond = mass / denom[..., None]
    base = mass.sum(1, keepdim=True)
    features = torch.cat(
        (
            torch.stack(
                (
                    torch.ones_like(now),
                    (2 * z[:, None] - 1).expand_as(now),
                    now,
                    now - prev,
                ),
                2,
            ),
            base.expand_as(cond),
        ),
        2,
    )
    relation = torch.cat((signed[..., None], contrast[..., None], cond - base), 2)
    return now, prev, features, relation / (0.0001 + relation.square()).sqrt(), cond


def calibrate(w, z, info, features):
    now, prev, x, rel, cond = features
    plain = x @ w[:32].view(8, 4)
    delta = rel @ w[48:72].view(6, 4)

    def output(amount):
        tilt = ((plain + amount * delta).tanh() @ w[72:76]).exp()
        scores = tilt * now
        return (scores[..., None] * cond).sum(1) / scores.sum(1, keepdim=True)

    center = output(0.0)
    dp = output(1.0) - center
    dm = output(-1.0) - center
    phi = torch.stack(
        (
            torch.ones_like(z),
            2 * z - 1,
            now.square().sum(1),
            (now - prev).abs().sum(1),
            center.max(1).values,
            dp.abs().sum(1),
            dm.abs().sum(1),
            (dp * dm).sum(1),
        ),
        1,
    )
    value = phi @ w[80:].view(8, 2)
    strength = value.max(1).values.clamp(0.0, 0.002) / 0.002
    gain = torch.where(value[:, 0] >= value[:, 1], strength, -strength)
    tilt = ((plain + gain[:, None, None] * delta).tanh() @ w[72:76]).exp()
    factor = tilt / (tilt * now).sum(1, keepdim=True)
    answer = ((now * factor)[..., None] * cond).sum(1)
    alpha = (info @ w[76:80]).sigmoid()
    return answer, factor, alpha, gain


def stream(
    data,
    core,
    start,
    group,
    policy,
    rule="trained",
    *,
    dense=False,
    invert=False,
    retain=False,
    log=None,
):
    # Only L and H are forwarded. The full joint is built in the test reference only.
    g = torch.tensor(group, dtype=torch.long)
    size = len(set(group))
    assert len(group) == 9 and set(group) == set(range(size))
    prior = start.new_tensor(arena.base.MASS)[None, :, None, None]
    left = start.sum(2)[:, None] * prior
    wire = arena.norm(start, 2)[:, None].expand(-1, size, -1, -1, -1).contiguous()
    scale, lag, fade = start.new_tensor(core[:3]).sigmoid() * start.new_tensor(
        [0.8, 0.8, 0.5]
    )
    theta = start.new_tensor(core[3:])
    outputs = []
    digests = []
    audit = []
    for t in range(data[3].shape[1]):
        obs, mask, tab = [data[j][:, t] for j in (3, 4, 5)]
        signs = data[1][:, t + 2 : t + 5, 40].flip(-1)
        if t and invert:
            wire = wire.flip(1)
        joint = conditional = None
        if dense:
            joint = left.unsqueeze(3) * wire[:, g] * obs[:, None]
            z = joint.sum((1, 2, 3, 4))
            joint = joint / z[:, None, None, None, None]
            post = joint.sum(3)
            raw = joint.sum(1)
        else:
            mass = wire * obs[:, None]
            weighted = left * mass.sum(3)[:, g]
            z = weighted.sum((1, 2, 3))
            post = weighted / z[:, None, None, None]
            conditional = arena.norm(mass, 3)
            raw = (collect(post, g, size).unsqueeze(3) * conditional).sum(1)
        assert z.min() > 0
        now = post.sum((2, 3))
        change = (now - left.sum((2, 3))).abs().sum(1)
        info = torch.stack(
            [torch.ones_like(z), 2 * z - 1, now.square().sum(1), change], 1
        )
        features = describe(left, post, raw, z, conditional, g, mask, tab, joint)
        answer, factor, alpha, gain = calibrate(policy.weights, z, info, features)
        rate = policy.rate(rule, alpha, gain, now, factor, info)
        assert rate.shape == alpha.shape and rate.min() >= 0 and rate.max() <= 1
        multiplier = 1 + rate[:, None] * (factor - 1)
        carried = post * multiplier[:, :, None, None]
        assert (carried.sum((1, 2, 3)) - 1).abs().max() < 1.0e-10
        if log is not None:
            log.append(
                torch.cat(
                    [
                        info,
                        gain[:, None],
                        alpha[:, None],
                        rate[:, None],
                        now,
                        factor,
                        carried.sum((2, 3)),
                        features[-1].flatten(1),
                    ],
                    1,
                )
            )
        reset = (fade * (info @ theta).sigmoid())[:, None, None, None]
        f = arena.base.switches(left, scale, lag, signs)[..., None].expand(
            -1, -1, -1, 2
        )
        if dense:
            joint = joint * multiplier[:, :, None, None, None]
            raw = joint.sum(1)
            after = (1 - reset[..., None]) * joint + reset[..., None] * prior[
                ..., None
            ] * raw[:, None]
            moved = arena.state.redistribute(
                after, left.new_full((len(left), 2), 0.1), True
            )
            switch = moved * f.unsqueeze(3)
            full = moved * (1 - f.unsqueeze(3)) + switch.flip(-1)
            left = full.sum(3)
            wire = arena.norm(collect(full, g, size), 3)
        else:
            # The redraw branch uses the common unnormalised wiring mass, independent of the new cause.
            v = 0.9 * conditional + 0.1 * arena.state.neighbor(conditional)
            raw = (collect(carried, g, size).unsqueeze(3) * conditional).sum(1)
            common = 0.9 * raw + 0.1 * arena.state.neighbor(raw)
            keep = (1 - reset) * carried
            draw = reset * prior

            def moved_by(prob, keep=keep, draw=draw, v=v, common=common):
                a = collect(keep * prob, g, size).unsqueeze(3)
                b = collect(draw * prob, g, size).unsqueeze(3)
                return a * v + b * common[:, None]

            updated = moved_by(1 - f) + moved_by(f).flip(-1)
            after = keep + draw * carried.sum(1, keepdim=True)
            left = after * (1 - f) + (after * f).flip(-1)
            assert (updated.sum(3) - collect(left, g, size)).abs().max() < 1.0e-10
            wire = arena.norm(updated, 3)
        assert (
            min(left.min(), wire.min()) >= 0
            and (left.sum((1, 2, 3)) - 1).abs().max() < 1.0e-10
        )
        outputs.append(answer)
        if retain:
            digests.append(fingerprint(left, wire, answer))
            audit.append((left, wire))
    return torch.stack(outputs, 1), digests, audit


class Feedback(Four):
    name = "feedback"

    def rules(self):
        return ["trained"] * 20

    def rate(self, rule, alpha, gain, now, factor, info):
        if rule == "zero":
            return torch.zeros_like(alpha)
        if rule == "one":
            return torch.ones_like(alpha)
        assert rule == "trained"
        return alpha

    def controls(self):
        return {}


def all_predictions(data, core, start, policy):
    return torch.stack(
        [
            stream(data, core, start, g, policy, r)[0]
            for g, r in zip(policy.options(), policy.rules(), strict=True)
        ],
        1,
    )


def grid(data, core, init, policy, checks, original):
    candidates = all_predictions(data, core, mixture(init), policy)

    def fit(gold):
        report = policy.fit(init, candidates, gold)
        return dict(
            options=policy.options(),
            rules=policy.rules(),
            panel=candidates.tolist(),
            **report,
        )

    return fit


def fit_selector(first, n, coef, core, clock, selector, policy):
    groups, sealed, records, locked, signals, paths, _, _ = previous.acquire(
        first + 40000, n, coef, core, clock
    )
    fixed = [prefix(p, e) for p, e in zip(paths, signals, strict=True)]
    x = np.array([f for _, f in fixed])
    init = prior([r[0] for r in records], coef)
    pred = []
    cost = []
    ordered = ("reference", "cell", "time", "memory")
    for key in ordered:
        data = groups[key]
        checks = locked[key]
        seen = (
            torch.arange(20)[None, :] == torch.tensor([c[0] for c in checks])[:, None]
        )
        small, _, rows = compact(data, core, init, seen, Projection())
        dense, _, other = compact(data, core, init, seen, Projection(), True)
        assert rows == other and agree(small[0], dense[0]) < 1.0e-10
        direct = blocks.b.forward(data, core, "full", 0)
        rank(direct)
        if key == "reference":
            train_cut = grid(data, core, init, policy, checks, small[0])

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    calibration = train_cut(gold)
    hit = scores(pred, gold)
    fitted = selector.fit(x, hit)
    return {
        "rule": policy.name,
        "calibration": calibration,
        "name": selector.name,
        "features": fixed,
        "paths": paths,
        "signals": signals,
        "checks": [locked[k] for k in ordered],
        "gold": gold.tolist(),
        "predictions": [[p.tolist() for p in pair] for pair in pred],
        "hit": hit.tolist(),
        "weights": fitted,
        "rows": cost,
    }


def compare(data, core, coef, public, calls, policy, main, original):
    w, p = init = prior(public, coef)
    start = mixture(init)
    g = policy.chosen()
    rule = policy.rules()[policy.index]
    ix = torch.arange(len(calls))
    errors = []

    def verified(initial, ledger=None):
        answer, states, tape = stream(
            data, core, initial, g, policy, rule, retain=True, log=ledger
        )
        reference, _, ref = stream(
            data, core, initial, g, policy, rule, dense=True, retain=True
        )
        errors.append(checked(answer, reference))
        for u, v in zip(tape, ref, strict=True):
            for l, r in zip(u, v, strict=True):
                errors.append(float((l - r).abs().max()))
        assert max(errors) < 1.0e-10
        return answer, states, reference

    logs = [] if main else None
    pred, states, external = verified(start, logs)
    pooled = list(data)
    pooled[0] = start
    out = {"updated": pred, "updated_external": external}

    def execute(group=g, mode=rule, invert=False):
        return stream(data, core, start, group, policy, mode, invert=invert)[0]

    out["matched"] = blocks.b.forward(pooled, core, "full", 0)
    out["separate"] = old.compact(data, core, w[:, None], p[:, None])[0][:, 0]
    out["initial"] = execute((0,) * 9)
    out["mislinked"] = execute(invert=True)
    out["read_only"] = execute(mode="zero")
    out["full_write"] = execute(mode="one")
    out["unweighted"] = unweighted(data, core, start, g)[0]
    out["fixed_two"] = execute((0, 1, 0, 0, 0, 0, 0, 0, 0))
    out["fixed_four"] = execute(Four().options()[0])
    for key, ratio, mode in (
        ("calculated", 1.0, "trained"),
        ("calculated_read", 0.0, "zero"),
    ):
        out[key] = a.r.forward(pooled, core, policy.weights, "stateless", ratio)
        errors.append(checked(out[key], execute(tuple(range(9)), mode)))
    for key in (
        "read_only",
        "full_write",
        "initial",
        "mislinked",
        "calculated",
        "calculated_read",
    ):
        errors.append(checked(pred[:, 0], out[key][:, 0]))
    info = {
        "w": w.tolist(),
        "states": states,
        "group": g,
        "rule": rule,
        "rows": [len(ix)] * 20,
    }
    if main:
        cand = all_predictions(data, core, start, policy)
        errors.append(checked(pred, cand[:, policy.index]))
        info["panel"] = cand.tolist()
        info["ledger"] = torch.stack(logs, 1).tolist()
        for label, (group, mode) in policy.controls().items():
            out[label] = execute(group, mode)
        for t in range(1, 21):
            sub = arena.cut(data, ix, t)
            q, h, _ = stream(sub, core, start, g, policy, rule, retain=True)
            assert h == states[:t] and torch.equal(q, pred[:, :t])

    def restore(records):
        raw = [flip(r[0], r[1]) for r in records]
        adj = mixture(prior(raw, coef))
        corrected, h, _ = verified(adj)
        for history, target, sig in ((public, pred, states), (raw, corrected, h)):
            stage = mixture(prior(history, coef))
            q, s, _ = stream(data, core, stage, g, policy, rule, retain=True)
            assert sig == s and torch.equal(target, q)
        info.update(corrected=h, gap=max(errors))
        return corrected

    info["gap"] = max(errors)
    return out, info, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Feedback()
    changes = {}
    selector = Selector()
    design = Projection()
    clock = Conditional()

    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    policy.weights = torch.from_numpy(models["calculator"])
    assert policy.weights.shape == (96,)
    batch, certificate = examples(first, n, coef, core, clock)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), batch
    )
    extra, diary, witness = training(batch)
    fit = fit_selector(first, n, coef, core, clock, selector, policy)
    groups, sealed, records, locked, signals, paths, options, reader, picked = acquire(
        first, n, coef, core, clock, selector
    )
    parts = archive(records, coef)
    skip = groups["skip"]
    frozen = {}
    mixed = {}
    for key in ARMS:
        data, calls = groups[key], locked[key]
        errors = []
        (
            x,
            route,
            idx,
            _,
            _,
            _,
        ) = blocks.inspect_route(data, core, parts, params, errors)
        pred, _ = blocks.alternatives(
            data, core, parts, params, x, idx, avg, fixed, errors
        )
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
        if key in ("time", "cell", "plan", "self_direct"):
            mixed[key] = crossed(data, core, coef, public, calls, pred)
            v, changes[key], _ = compare(
                data,
                core,
                coef,
                public,
                calls,
                policy,
                False,
                torch.tensor(mixed[key]["predictions"]["memory"], dtype=x.dtype),
            )
            mixed[key]["predictions"].update({k: p.tolist() for k, p in v.items()})
            continue
        action = forward(
            data, core, coef, public, calls, design, pred, errors, options[key]
        )
        v, changes[key], redo = compare(
            data, core, coef, public, calls, policy, key == "memory", pred["memory"]
        )
        pred.update(v)
        if key == "memory":
            recover = redo
            online = torch.stack(reader.trace, 1)
            assert torch.equal(online, pred["memory"])
            pred["memory"] = online
        assert max(errors) < 1.0e-10
        frozen[key] = pred, calls, errors, action, x[..., 10].tolist()
    frozen["memory"][0]["repair_updated"] = recover(records)
    result = {}
    for key, (pred, calls, errors, action, trust) in frozen.items():
        details, states = action(records)
        for value in pred.values():
            rank(value)
        assert max(errors) < 1.0e-10
        result[key] = details, states
    gold = targets(sealed, frozen["reference"][0]["memory"])
    reports = {}
    for key, (pred, calls, errors, _, trust) in frozen.items():
        details, states = result[key]
        reports[key] = {
            "search": counts(calls),
            "stream_error": max(errors),
            "gold": gold.tolist(),
            "predictions": {k: v.tolist() for k, v in pred.items()},
            "checks": calls,
            "options": options[key],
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

    z = reports["memory"]
    z["reference"] = reports["reference"]
    assert reader.states == z["states"][0] and reader.rows == z["details"]["rows"]
    z.update(
        update=changes,
        method=policy.name,
        selector=fit,
        chosen=picked,
        crossed=mixed,
        clock=certificate,
        signals=signals,
        paths=paths,
        online={"rows": reader.rows, "hashes": reader.states},
    )
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
