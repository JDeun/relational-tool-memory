"""Learn an initial write from the cumulative gain over two answers."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_cloudberryauk import (
    crossed,
    step,
)
from rtm_repair_memodaydory_laurelbanktern import (
    fingerprint,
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

SEEDS = range(386501001, 386501009)


import rtm_repair_memodaydory_cloudsprucelark as experiment
from rtm_repair_memodaydory_cloudsprucelark import Timing
from rtm_repair_memodaydory_heathbaypipit import Force, brier, probe


class Horizon(experiment.Optional):
    name = "horizon"

    def fit_branches(self, events, forks, gold):
        super().fit_branches(events, forks, gold)
        self.one = experiment.Optional()
        self.one.cut = self.cut[:]
        x, y = [], []
        for i, (path, samples, ahead) in enumerate(
            zip(events, forks, self.future, strict=True)
        ):
            for j, ((t, a1, b1), (v, a2, b2)) in enumerate(
                zip(samples, ahead, strict=True)
            ):
                assert path[j * 2][0] == t == v <= 17
                x.append([1.0, *path[j * 2][1:4]])
                target = 0.0
                for offset, (left, right) in enumerate(((a1, b1), (a2, b2)), 1):
                    label = int(gold[i, t + offset])
                    target += brier(left[1], label) - brier(right[1], label)
                y.append(target)
        x, y = map(np.asarray, (x, y))
        penalty = np.diag([0.0, 1.0, 1.0, 1.0])
        w = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        assert abs(x.T @ (x @ w - y) + penalty @ w).max() < 1.0e-10
        self.two = [float(y.mean()), *w.tolist()]
        return self.cut

    def choose(self, fresh, used, prefer, z, d, h):
        score = self.two[1] + sum(
            v * w for v, w in zip((z, d, h), self.two[2:], strict=True)
        )
        return torch.where(fresh, score > EPS, ~used & prefer)


def horizon_probe(data, t, idx, core, l, r, policy, book):
    def roll(amount, dense):
        u, v = l, r
        out = []
        for j, m in enumerate((amount, 0.0, 0.0)):
            clock = Force(m)
            u, v, z, answer = step(
                data,
                t + j,
                idx,
                core,
                u,
                v,
                dense,
                torch.ones_like(idx, dtype=torch.bool),
                clock,
            )
            assert min(z) > 0
            out.append((z, answer))
        return out

    pair = []
    for m in (0.0, policy.high):
        compact_path = roll(m, False)
        for (mass_a, p), (mass_b, q) in zip(compact_path, roll(m, True), strict=True):
            assert max(float((mass_a - mass_b).abs().max()), agree(p, q)) < 1.0e-10
        pair.append(compact_path)
    assert agree(pair[0][0][1], pair[1][0][1]) < 1.0e-10
    for j, store in enumerate((book, policy.future), 1):
        paths = [
            list(zip(z.tolist(), p.tolist(), strict=True))
            for z, p in (r[j] for r in pair)
        ]
        for i, x, y in zip(idx.tolist(), *paths, strict=True):
            store[i].append([t, x, y])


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
        if probes is not None and t <= (17 if method == "constant" else 18):
            assert not dense
            if method == "constant":
                keep = eligible & (timing.age[idx] % 2 == 0)
                if keep.any():
                    horizon_probe(
                        data,
                        t,
                        idx[keep],
                        core,
                        left[keep],
                        right[keep],
                        policy,
                        probes,
                    )
            else:
                assert method == "updated"
                keep = eligible & (timing.age[idx] % 2 == 1) & ~timing.last[idx]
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
            forks = [[] for _ in checks]
            policy.future = [[] for _ in checks]
            trace, _, costs, events = run(
                data, core, init, seen, policy, "constant", probes=forks
            )
            assert rows == costs and agree(trace, small[0]) < 1.0e-10

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    cuts = policy.fit_branches(events, forks, gold)
    hit = scores(pred, gold)
    fitted = selector.fit(x, hit)
    return {
        "future": policy.future,
        "two": policy.two,
        "rule": policy.name,
        "cuts": cuts,
        "forks": forks,
        "high": policy.high,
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
    pred, details, restore = experiment.compare(
        data, core, coef, public, calls, policy, main, original
    )
    if main:
        when = torch.tensor([c[0] for c in calls])
        seen = torch.arange(20)[None, :] == when[:, None]
        init = prior(public, coef)
        p, _, cost, steps = experiment.run(
            data, core, init, seen, policy.one, "updated"
        )
        q, _, other, log = experiment.run(
            data, core, init, seen, policy.one, "updated", True
        )
        same = torch.arange(20)[None, :] <= when[:, None] + 1
        assert (
            agree(p, q) < 1.0e-10
            and agree(p[same], original[same]) < 1.0e-10
            and cost == other == details["rows"]
        )
        for a0, b0 in zip(steps, log, strict=True):
            assert np.max(np.abs(np.array(a0) - np.array(b0))) < 1.0e-10
        pred["single"] = p
        details["single"] = steps
        book = [[] for _ in calls]
        actual, state, rows, path = run(
            data, core, init, seen, policy, "updated", probes=book
        )
        assert torch.equal(actual, pred["updated"]) and state == details["states"]
        assert path == details["log"]["updated"] and rows == cost
        for i, seq in enumerate(book):
            for t, a0, b0 in seq:
                rate = path[i][t - when[i].item() - 1][5]
                answer = actual.new_tensor((b0 if rate else a0)[1])
                assert float((answer - actual[i, t + 1]).abs().max()) < 1.0e-10
        details["delayed"] = book
    return pred, details, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Horizon()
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
