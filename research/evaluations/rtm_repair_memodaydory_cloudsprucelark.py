"""Replay every legal pair schedule, with a causal decision to defer twice."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import torch
from rtm_repair_memodaydory_cloudberryauk import (
    Timing as Schedule,
)
from rtm_repair_memodaydory_cloudberryauk import (
    crossed,
    step,
)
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

SEEDS = range(386101001, 386101009)


from rtm_repair_memodaydory_heathbaypipit import Gain, fit_selector, probe


class Optional(Gain):
    name = "optional"

    def choose(self, fresh, used, prefer, z, d, h):
        return prefer & (fresh | ~used)


class Timing(Schedule):
    def rates(self, t, idx, z, d, h, rho):
        tag = self.method
        age = self.age[idx]
        fresh = age % 2 == 0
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
        elif tag == "alternate":
            prefer = age % 4 == 0
        active = torch.where(fresh, prefer, ~self.last[idx])
        if tag in ("updated", "boost"):
            active = self.policy.choose(fresh, self.last[idx], prefer, z, d, h)
        if tag == "hold":
            active = torch.zeros_like(fresh)
        rate = torch.where(
            fresh & (t == 18),
            torch.full_like(z, 0.1),
            active.to(z.dtype) * self.policy.high,
        )
        if tag in ("constant", "reset_only"):
            rate = torch.full_like(z, 0.1)
        elif tag == "never":
            rate = torch.zeros_like(z)
        if tag not in ("reset_only", "boost"):
            more = torch.zeros_like(more)
        out = torch.where(more, (1 + rho) * 0.5, rho)
        self.last[idx] = rate > 0
        self.age[idx] += 1
        self.charged += int((rate > 0).sum())
        arr = torch.stack((z, d, h, rho, rate, out), 1).tolist()
        for i, v in zip(idx.tolist(), arr, strict=True):
            self.log[i].append([t, *v])
        return rate, out


class Motion:
    def __init__(self, rate):
        self.rate = rate
        self.total = 0

    def rates(self, t, idx, z, d, h, rho):
        assert len(z) == len(self.rate)
        return self.rate, rho


def advance(data, t, core, ids, left, right, moves):
    results = []
    for start in range(0, len(ids), 512):
        s = slice(start, start + 512)
        method = Motion(moves[s])
        one = ids[s]
        l, r, _, p = step(
            data,
            t,
            one,
            core,
            left[s],
            right[s],
            False,
            torch.ones_like(one, dtype=torch.bool),
            method,
        )
        assert method.total == int((moves[s] > 0).sum())
        results.append((l, r, p))
    return tuple(torch.cat(v) for v in zip(*results, strict=True))


def digit(seq, j, m):
    pair = (seq[2 * j][5], seq[2 * j + 1][5])
    return ((m, 0.0), (0.0, m), (0.0, 0.0)).index(pair)


CHECK = ("updated", "forced", "first", "last", "hold", "alternate", "opposite")


def explore(data, core, calls, cache, pred, paths, m):
    # A shared prefix is expanded only at its first decision in a pair.
    out = []
    for i, (c, *_) in enumerate(calls):
        start, l, r = cache[i]
        assert c == start
        left, right = l[None], r[None]
        ids = torch.tensor([i])
        k = (18 - c) // 2
        known = {name: 0 for name in CHECK}
        code = torch.zeros(1, dtype=torch.long)
        for x in rank(pred["updated"][i, : c + 1]):
            code = code * 4 + x
        charged = rows = 0
        gap = 0.0
        for t in range(c + 1, 20):
            j = t - c - 1
            if j < 2 * k:
                if j % 2 == 0:
                    for name in CHECK:
                        known[name] = known[name] * 3 + digit(paths[name][i], j // 2, m)
                    ids, left, right, code = (
                        v.repeat_interleave(3, 0) for v in (ids, left, right, code)
                    )
                moves = (torch.arange(len(ids)) % 3 == j % 2).to(l.dtype) * m
            else:
                moves = left.new_full((len(ids),), 0.1)
            rows += len(ids)
            charged += int((moves > 0).sum())
            left, right, p = advance(data, t, core, ids, left, right, moves)
            if j < 2 * k and j % 2 == 0:
                siblings = p.reshape(-1, 3, 4)
                assert torch.equal(siblings[:, 0], siblings[:, 1]) and torch.equal(
                    siblings[:, 0], siblings[:, 2]
                )
            check = p[list(known.values())]
            wanted = torch.stack([pred[n][i, t] for n in CHECK])
            gap = max(gap, agree(check, wanted))
            code = code * 4 + rank(p)
        assert len(code) == 3**k and int(code.max()) < 4**20
        out.append(
            {
                "c": c,
                "k": k,
                "answers": code.tolist(),
                "matches": known,
                "gap": gap,
                "rows": rows,
                "moves": charged,
            }
        )
    return out


def run(data, core, init, seen, policy, method, dense=False, probes=None, cache=None):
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
        if probes is not None and t <= 17:
            assert method == "constant" and not dense
            keep = eligible & (timing.age[idx] % 2 == 0)
            if keep.any():
                probe(
                    data,
                    t,
                    idx[keep],
                    core,
                    left[keep],
                    right[keep],
                    policy.high,
                    probes,
                )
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
            if cache is not None:
                for i0, u0, v0 in zip(
                    confirmed.nonzero().flatten().tolist(), u, v, strict=True
                ):
                    assert i0 not in cache
                    cache[i0] = (t, u0.clone(), v0.clone())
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


def compare(data, core, coef, public, calls, policy, main, original):
    when = torch.tensor([c[0] for c in calls])
    seen = torch.arange(20)[None, :] == when[:, None]
    init = prior(public, coef)
    methods = ["updated"]
    if main:
        methods.extend(
            (
                "constant",
                "forced",
                "hold",
                "boost",
                "alternate",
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
    cache = {}
    probes = [[] for _ in calls]
    for name in methods:
        p, h, cost, steps = run(
            data,
            core,
            init,
            seen,
            policy,
            name,
            probes=probes if name == "constant" else None,
            cache=cache if main and name == "updated" else None,
        )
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
            events = steps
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
    if main:
        details.update(
            events=events,
            forks=probes,
            tree=explore(data, core, calls, cache, result, journal, policy.high),
        )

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


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Optional()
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
