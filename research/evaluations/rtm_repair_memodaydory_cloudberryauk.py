"""Allocate one real relation mix per pair of post-verification steps."""

import json
from statistics import median

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_citrusbaytern import base, norm, state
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

SEEDS = range(382101001, 382101009)


class Surprise:
    name = "surprise"

    def fit(self, records):
        rows = [v for seq in records for v in seq]
        self.cut = [median(p) for p in list(zip(*rows, strict=True))[1:4]]
        return self.cut

    def signals(self, z, d, h):
        rare = z < self.cut[0] - EPS
        cause = d > self.cut[1] + EPS
        return rare & ~cause, rare & cause


class Timing:
    def __init__(self, policy, method, n):
        self.policy = policy
        self.method = method
        self.log = [[] for _ in range(n)]
        self.total = 0
        self.charged = 0
        self.last = torch.zeros(n, dtype=torch.bool)
        self.age = torch.zeros(n, dtype=torch.long)

    def rates(self, t, idx, z, d, h, rho):
        tag = self.method
        fresh = self.age[idx] % 2 == 0
        if tag == "constant":
            prefer = torch.zeros_like(fresh)
            more = torch.zeros_like(fresh)
        else:
            prefer, more = self.policy.signals(z, d, h)
        if tag == "first":
            prefer = torch.ones_like(fresh)
        elif tag == "last":
            prefer = torch.zeros_like(fresh)
        elif tag == "opposite":
            prefer = ~prefer
        active = torch.where(fresh, prefer, ~self.last[idx])
        rate = torch.where(
            fresh & (t == 18), torch.full_like(z, 0.1), active.to(z.dtype) * 0.2
        )
        if tag in ("constant", "reset_only"):
            rate = torch.full_like(z, 0.1)
        elif tag == "never":
            rate = torch.zeros_like(z)
        if tag in ("constant", "move_only", "never"):
            more = torch.zeros_like(more)
        out = torch.where(more, (1 + rho) * 0.5, rho)
        self.last[idx] = rate > 0
        self.age[idx] += 1
        self.charged += int((rate > 0).sum())
        arr = torch.stack((z, d, h, rho, rate, out), 1).tolist()
        for i, v in zip(idx.tolist(), arr, strict=True):
            self.log[i].append([t, *v])
        return rate, out


def step(data, t, idx, core, l, r, dense, eligible, timing):
    old_right = r
    # Continue at the original absolute index, including the history of signs.
    obs, mask, tab = [data[j][idx, t] for j in (3, 4, 5)]
    signs = data[1][idx, t + 2 : t + 5, 40].flip(-1)
    scale, lag, fade = l.new_tensor(core[:3]).sigmoid() * l.new_tensor([0.8, 0.8, 0.5])
    prior = l.new_tensor(base.MASS)[None, :, None, None]
    if dense:
        mass = l.unsqueeze(3) * r.unsqueeze(1) * obs[:, None]
        z = mass.sum((1, 2, 3, 4))
        full = mass / z[:, None, None, None, None]
        post, raw = full.sum(3), full.sum(1)
    else:
        post, r, z = state.compact_step(l, r, obs)
        raw = post.sum(1).unsqueeze(2) * r
    assert z.min() > 0
    ans = base.answers(raw, mask, tab)
    now = post.sum((2, 3))
    old = l.sum((2, 3))
    info = torch.stack(
        [torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)],
        1,
    )
    reset = (fade * (info @ l.new_tensor(core[3:])).sigmoid())[:, None, None, None]
    rate = torch.full_like(z, 0.1)
    if t < 19 and eligible.any():
        j = eligible
        # TV of the conditional wiring change, weighted by the new context mass.
        h = (raw[j] - post[j].sum(1).unsqueeze(2) * old_right[j]).abs().flatten(1).sum(
            1
        ) * 0.5
        rate[j], reset[j, 0, 0, 0] = timing.rates(
            t, idx[j], z[j], info[j, 3] * 0.5, h, reset[j, 0, 0, 0]
        )
    f = base.switches(l, scale, lag, signs)
    edge = f[..., None].expand(-1, -1, -1, 2)
    if dense:
        tmp = (
            full * (1 - reset[..., None])
            + full.sum(1, keepdim=True) * prior[..., None] * reset[..., None]
        )
        moved = state.redistribute(tmp, rate[:, None].expand(-1, 2), True)
        kernel = torch.where(
            torch.eye(2, dtype=torch.bool), 1 - edge[..., None], edge[..., None]
        )
        nxt = torch.einsum("bcswi,bcsij->bcswj", moved, kernel)
        left, right = nxt.sum(3), norm(nxt.sum(1), 2)
    else:
        after = post * (1 - reset) + post.sum(1, keepdim=True) * prior * reset
        use = rate > 0
        moved = r.clone()
        if use.any():
            chosen = r[use]
            g = rate[use, None, None, None]
            moved[use] = (1 - g) * chosen + g * state.neighbor(chosen)
            timing.total += len(chosen)
        left, right = state.transport(after, moved, edge)
    return left, right, z, ans


def run(data, core, init, seen, policy, method, dense=False):
    timing = Timing(policy, method, len(seen))
    audit = None
    rule = Projection()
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
        eligible = live.sum(1)[idx] == 1
        left, right, joint, ans = step(
            data, t, idx, core, left, right, dense, eligible, timing
        )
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
        tape.append(result)
    if not dense:
        eligible = sum(len(seq) for seq in timing.log)
        assert sum(rows) - eligible + timing.charged == timing.total
    return torch.stack(tape, 1), hashes, rows, timing.log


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
            trace, _, costs, events = run(data, core, init, seen, policy, "constant")
            assert rows == costs and agree(trace, small[0]) < 1.0e-10
            cuts = policy.fit(events)
        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    hit = scores(pred, gold)
    fitted = selector.fit(x, hit)
    return {
        "rule": policy.name,
        "cuts": cuts,
        "events": events,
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
    init = prior(public, coef)
    methods = ["updated"]
    if main:
        methods.extend(
            (
                "constant",
                "move_only",
                "reset_only",
                "never",
                "first",
                "last",
                "opposite",
            )
        )
    result = {}
    journal = {}
    errors = []
    for name in methods:
        p, h, cost, steps = run(data, core, init, seen, policy, name)
        direct, _, other, extra = run(data, core, init, seen, policy, name, True)
        assert cost == other and sum(cost) == 20 * len(calls) + 5 * sum(
            x[0] + 1 for x in calls
        )
        for a0, b0 in zip(steps, extra, strict=True):
            assert np.max(np.abs(np.array(a0) - np.array(b0))) < 1.0e-10
        errors.append(agree(p, direct))
        same = torch.arange(20)[None, :] <= when[:, None] + 1
        errors.append(agree(p[same], original[same]))
        if name == "constant":
            errors.append(agree(p, original))
            continue
        result[name] = p
        journal[name] = steps
        if name == "updated":
            path = h
            result["updated_external"] = direct
            if main:
                for t in range(1, 21):
                    sub = arena.cut(data, torch.arange(len(when)), t)
                    sub[7] = data[7][:, :t]
                    q, r, n, log = run(sub, core, init, seen[:, :t], policy, name)
                    assert r == h[:t] and cost[:t] == n and torch.equal(q, p[:, :t])
                    assert log == [[v for v in seq if v[0] < t] for seq in steps]
    assert max(errors) < 1.0e-10
    details = {"log": journal, "rows": cost, "gap": max(errors), "states": path}

    def restore(records):
        corrected = [flip(r[0], r[1]) for r in records]
        p, h, c, events = run(
            data, core, prior(corrected, coef), seen, policy, "updated"
        )
        dense = run(data, core, prior(corrected, coef), seen, policy, "updated", True)[
            0
        ]
        assert agree(p, dense) < 1.0e-10 and cost == c
        for origin, target, hashes, log in [
            (public, result["updated"], path, journal["updated"]),
            (corrected, p, h, events),
        ]:
            v, u, n, replay = run(
                data, core, prior(origin, coef), seen, policy, "updated"
            )
            assert torch.equal(v, target) and u == hashes and n == c and log == replay
        details["corrected"] = h
        return p

    return result, details, restore


def crossed(data, core, coef, public, calls, pred):
    init = prior(public, coef)
    seen = torch.arange(20)[None, :] == torch.tensor([v[0] for v in calls])[:, None]
    small, _, rows = compact(data, core, init, seen, Projection())
    dense, _, other = compact(data, core, init, seen, Projection(), True)
    assert rows == other and sum(rows) == len(calls) * 20 + 5 * sum(
        v[0] + 1 for v in calls
    )
    values = {
        "memory": small[0],
        "external": dense[0],
        "adjust": pred["adjust"],
        "adapter": pred["adapter"],
    }
    values["disabled"] = old.compact(data, core, init[0][:, None], init[1][:, None])[0][
        :, 0
    ]
    assert agree(small[0], dense[0]) < 1.0e-10
    for p in values.values():
        rank(p)
    return {
        "checks": calls,
        "rows": rows,
        "gap": agree(small[0], dense[0]),
        "predictions": {k: v.tolist() for k, v in values.items()},
    }


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Surprise()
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
