"""Keep a learned dependence between cause modes and wiring without the full joint."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_birchgladewarbler import Fixed, reduced
from rtm_repair_memodaydory_cloudberryauk import crossed
from rtm_repair_memodaydory_laurelbanktern import (
    fingerprint,
    flip,
)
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

SEEDS = range(392301001, 392301009)


def collect(value, groups, n):
    dest = value.new_zeros((len(value), n, *value.shape[2:]))
    return dest.index_add_(1, groups, value)


def stream(data, core, start, group, *, dense=False, invert=False, retain=False):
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
        answer = arena.base.answers(raw, mask, tab)
        now = post.sum((2, 3))
        change = (now - left.sum((2, 3))).abs().sum(1)
        info = torch.stack(
            [torch.ones_like(z), 2 * z - 1, now.square().sum(1), change], 1
        )
        reset = (fade * (info @ theta).sigmoid())[:, None, None, None]
        f = arena.base.switches(left, scale, lag, signs)[..., None].expand(
            -1, -1, -1, 2
        )
        if dense:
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
            common = 0.9 * raw + 0.1 * arena.state.neighbor(raw)
            keep = (1 - reset) * post
            draw = reset * prior

            def moved_by(prob, keep=keep, draw=draw, v=v, common=common):
                a = collect(keep * prob, g, size).unsqueeze(3)
                b = collect(draw * prob, g, size).unsqueeze(3)
                return a * v + b * common[:, None]

            updated = moved_by(1 - f) + moved_by(f).flip(-1)
            after = keep + draw * post.sum(1, keepdim=True)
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


def all_predictions(data, core, s, policy):
    return torch.stack([stream(data, core, s, g)[0] for g in policy.options()], 1)


def mixture(init):
    w, p = init
    return (w[:, :, None, None, None] * p).sum(1)


class Groups(Fixed):
    name = "groups"

    def options(self):
        sets = (
            [{c} for c in range(9)]
            + [{i, j} for i in range(3, 6) for j in range(6, 9)]
            + [{0, 1, 2}, {3, 4, 5}]
        )
        return [tuple(int(c in bucket) for c in range(9)) for bucket in sets]

    def chosen(self):
        return self.options()[self.index]

    def controls(self):
        return {}


def grid(data, core, init, policy, checks, original):
    candidates = all_predictions(data, core, mixture(init), policy)

    def fit(gold):
        report = policy.fit(init, candidates, gold)
        return dict(options=policy.options(), panel=candidates.tolist(), **report)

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
    ix = torch.arange(len(calls))
    errors = []

    def verified(initial):
        answer, states, a = stream(data, core, initial, g, retain=True)
        reference, _, b = stream(data, core, initial, g, dense=True, retain=True)
        errors.append(checked(answer, reference))
        for u, v in zip(a, b, strict=True):
            for l, r in zip(u, v, strict=True):
                errors.append(float((l - r).abs().max()))
        assert max(errors) < 1.0e-10
        return answer, states, reference

    pred, states, external = verified(start)
    pooled = list(data)
    pooled[0] = start
    out = {"updated": pred, "updated_external": external}
    out["matched"] = blocks.b.forward(pooled, core, "full", 0)
    out["separate"] = old.compact(data, core, w[:, None], p[:, None])[0][:, 0]
    out["initial"] = stream(data, core, start, (0,) * 9)[0]
    out["mislinked"] = stream(data, core, start, g, invert=True)[0]
    errors.append(
        checked(out["initial"], reduced(data, core, init, torch.zeros_like(ix))[0])
    )
    errors.append(
        checked(out["matched"], stream(data, core, start, tuple(range(9)))[0])
    )
    info = {"w": w.tolist(), "states": states, "group": g, "rows": [len(ix)] * 20}
    if main:
        cand = all_predictions(data, core, start, policy)
        errors.append(checked(pred, cand[:, policy.index]))
        info["panel"] = cand.tolist()
        for label, group in policy.controls().items():
            out[label] = stream(data, core, start, group)[0]
        for t in range(1, 21):
            sub = arena.cut(data, ix, t)
            q, h, _ = stream(sub, core, start, g, retain=True)
            assert h == states[:t] and torch.equal(q, pred[:, :t])

    def restore(records):
        raw = [flip(r[0], r[1]) for r in records]
        adj = mixture(prior(raw, coef))
        corrected, h, _ = verified(adj)
        for history, target, sig in ((public, pred, states), (raw, corrected, h)):
            stage = mixture(prior(history, coef))
            q, s, _ = stream(data, core, stage, g, retain=True)
            assert sig == s and torch.equal(target, q)
        info.update(corrected=h, gap=max(errors))
        return corrected

    info["gap"] = max(errors)
    return out, info, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Groups()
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
