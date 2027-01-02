"""Reintroduce archive hypotheses before an observation, then merge after verification."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_cloudberryauk import crossed
from rtm_repair_memodaydory_hawthornbaykite import direct as six
from rtm_repair_memodaydory_laurelbanktern import (
    fingerprint,
    flip,
    normalize,
    project_mixture,
)
from rtm_repair_memodaydory_sageharborwren import (
    ARMS,
    EPS,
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

SEEDS = range(390101001, 390101009)


def first_minimum(losses):
    return int((losses <= losses.min() + 1.0e-12).nonzero()[0, 0])


def checked(p, q):
    gap = float((p - q).abs().max())
    assert gap < 1.0e-10 and torch.equal(rank(p), rank(q))
    return gap


class Return:
    name = "return"

    def fit(self, loss, w):
        rates = loss.sum(0) / loss.new_tensor(self.lengths).sum()
        self.index = first_minimum(rates)
        leave = []
        for j in range(len(w) // 8):
            ix = (torch.arange(len(w)) // 8) != j
            if ix.any():
                leave.append(
                    first_minimum(
                        loss[ix].sum(0) / loss.new_tensor(self.lengths)[ix].sum()
                    )
                )
        return {"index": self.index, "leave": leave, "objective": rates.tolist()}

    def move(self, previous, origin, basic, h, reverse=False):
        target = origin.flip(-1) if reverse else origin
        return (1 - h) * previous + h * target


def propagate(
    origin, votes, when, policy, rates, *, always=False, temporary=False, reverse=False
):
    # Parallel independent six-state direct readers. The current answer never decides its own weight.
    panel, joint, basic = votes
    u = origin[:, None, :]
    prev = u.expand(-1, len(rates), -1)
    h = origin.new_tensor(rates)[None, :, None]
    emitted = []
    for t in range(panel.shape[1]):
        candidate = (
            prev if not t else policy.move(prev, u, basic[:, t, None, :], h, reverse)
        )
        if not always:
            candidate = torch.where((t <= when)[:, None, None], candidate, prev)
        after = normalize(candidate * joint[:, t, None, :])
        emitted.append((after[..., None] * panel[:, t, None, :, :]).sum(2))
        prev = normalize(prev * joint[:, t, None, :]) if temporary else after
    return torch.stack(emitted, 1)


def pack(votes, lengths):
    return [[v[i, :n].tolist() for v in votes] for i, n in enumerate(lengths)]


def grid(data, core, init, policy, checks, original):
    w, _p = init
    when = torch.tensor([v[0] for v in checks])
    votes = six(data, core, init)
    keep = torch.arange(20)[None, :] <= when[:, None]
    candidates = propagate(w, votes, when, policy, [j / 16 for j in range(17)])
    checked(candidates[:, :, 0][keep], original[keep])
    policy.lengths = (when + 1).tolist()
    journal = pack(votes, policy.lengths)

    def fit(gold):
        labels = torch.nn.functional.one_hot(gold.long(), 4).to(candidates.dtype)
        sums = (
            (candidates - labels[:, :, None]).square().sum(3) * keep[:, :, None]
        ).sum(1)
        config = policy.fit(sums, w)
        return dict(w=w.tolist(), loss=sums.tolist(), votes=journal, **config)

    return fit


def evolve(data, core, init, seen, rule, policy, h, dense=False, reverse=False):
    audit = None
    origin = init[0]
    mass, p = init
    batch = len(p)
    live = torch.ones_like(mass, dtype=torch.bool)
    p = p.flatten(0, 1)
    left = p.sum(2)[:, None] * p.new_tensor(arena.base.MASS)[None, :, None, None]
    right = arena.norm(p, 2)
    tape = []
    rows = []
    hashes = []
    for t, confirmed in enumerate(seen.unbind(1)):
        idx, hyp = live.nonzero(as_tuple=True)
        rows.append(len(idx))
        # Both likelihoods use the same incoming state. Only the actual joint observation moves it.
        basic = arena.state.compact_step(left, right, data[7][idx, t])[2]
        if t:
            active = live.all(1)
            lik = torch.zeros_like(mass)
            lik[idx, hyp] = basic
            mass = mass.clone()
            mass[active] = policy.move(
                mass[active], origin[active], lik[active], h, reverse
            )
        left, right, joint, ans = arena.step(data, t, idx, core, left, right, dense)
        assert basic.min() > 0 and (joint <= basic + EPS).all()
        ratio = joint / basic
        assert (ratio <= 1 + EPS).all()
        base = torch.zeros_like(mass)
        base[idx, hyp] = mass[idx, hyp] * basic
        before = normalize(base)
        update = torch.zeros_like(mass)
        update[idx, hyp] = mass[idx, hyp] * joint if dense else before[idx, hyp] * ratio
        after = normalize(update)
        panel = ans.new_zeros(batch, 6, 4)
        panel[idx, hyp] = ans
        result = (after[..., None] * panel).sum(1)
        mass = after.clone()
        chosen = mass.clone()
        if confirmed.any():
            q = rule.select(before[confirmed], after[confirmed])
            chosen[confirmed] = q
            take = confirmed[idx]
            assert torch.equal(hyp[take].view(-1, 6), torch.arange(6).expand(len(q), 6))
            u, v = project_mixture(
                q,
                left[take].unflatten(0, (-1, 6)),
                right[take].unflatten(0, (-1, 6)),
                dense,
                audit,
            )
            at = take & (hyp == 0)
            left[at], right[at] = u, v
            # This slot represents the whole projected mixture, not mask zero.
            mass[confirmed] = 0.0
            mass[confirmed, 0] = 1.0
        keep = mass[idx, hyp] > 0
        left, right = left[keep], right[keep]
        live = mass > 0
        assert len(left) == int(live.sum())
        hashes.append(fingerprint(left, right, mass, live, result))
        tape.append((result, before, after, chosen))
    return tuple(torch.stack(col, 1) for col in zip(*tape, strict=True)), hashes, rows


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
            train_prior = grid(data, core, init, policy, checks, small[0])

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    calibration = train_prior(gold)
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
    when = torch.tensor([c[0] for c in calls])
    seen = torch.arange(20)[None, :] == when[:, None]
    keep = torch.arange(20)[None, :] <= when[:, None]
    ix = torch.arange(len(when))
    w, p = prior(public, coef)
    h = policy.index / 16

    def reader(weight=w, components=p, dense=False, rate=h, reverse=False):
        return evolve(
            data,
            core,
            (weight, components),
            seen,
            Projection(),
            policy,
            rate,
            dense,
            reverse,
        )

    trace, hashes, rows = reader()
    dense, _, other = reader(dense=True)
    assert rows == other and sum(rows) == 20 * len(calls) + 5 * sum(
        c[0] + 1 for c in calls
    )
    errors = [checked(x, y) for x, y in zip(trace, dense, strict=True)]
    pred = {"updated": trace[0], "updated_external": dense[0]}
    pooled = list(data)
    pooled[0] = (w[:, :, None, None, None] * p).sum(1)
    pred["matched"] = blocks.b.forward(pooled, core, "full", 0)
    votes = six(data, core, (w, p))

    def simulate(rate=h, **kw):
        return propagate(w, votes, when, policy, [rate], **kw)[:, :, 0]

    pred["separate"] = simulate()
    pred["always"] = simulate(always=True)
    near = torch.arange(20)[None, :] <= when[:, None] + 1
    errors.append(checked(trace[0][near], pred["separate"][near]))
    errors.append(checked(trace[0][:, 0], pred["matched"][:, 0]))
    details = {"w": w.tolist(), "h": h, "states": hashes, "rows": rows}
    if main:
        details["votes"] = pack(votes, [20] * len(w))
        pred.update(
            endpoint=reader(rate=1.0)[0][0],
            inverted=reader(reverse=True)[0][0],
            read_only=torch.where(keep[..., None], simulate(temporary=True), original),
        )
        errors.extend(
            [
                checked(original, reader(rate=0.0)[0][0]),
                checked(pred["endpoint"][keep], simulate(1.0)[keep]),
                checked(pred["inverted"][keep], simulate(reverse=True)[keep]),
            ]
        )
        details["before"] = trace[1][ix, when].tolist()
        details["after"] = trace[2][ix, when].tolist()
        for t in range(1, 21):
            sub = arena.cut(data, ix, t)
            sub[7] = data[7][:, :t]
            q, states, n = evolve(
                sub, core, (w, p), seen[:, :t], Projection(), policy, h
            )
            assert states == hashes[:t] and rows[:t] == n
            for i, x in enumerate(q):
                assert torch.equal(x, trace[i][:, :t])
    details["gap"] = max(errors)

    def restore(records):
        def rebuild(raw, large=False):
            mass, components = prior(raw, coef)
            return reader(mass, components, large)

        corrected = [flip(r[0], r[1]) for r in records]
        answers, h, cost = rebuild(corrected)
        alt, _, count = rebuild(corrected, True)
        assert rows == cost == count
        for x, y in zip(answers, alt, strict=True):
            checked(x, y)
        for raw, target, sig in ((public, trace, hashes), (corrected, answers, h)):
            q, states, n = rebuild(raw)
            assert states == sig and n == rows
            for x, y in zip(target, q, strict=True):
                assert torch.equal(x, y)
        details["corrected"] = h
        return answers[0]

    return pred, details, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Return()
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
