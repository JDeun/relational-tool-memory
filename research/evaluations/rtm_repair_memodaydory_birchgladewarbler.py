"""Choose when to merge competing archive states, independently of the actual query."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_cloudberryauk import crossed
from rtm_repair_memodaydory_laurelbanktern import (
    fingerprint,
    flip,
    normalize,
    project_mixture,
)
from rtm_repair_memodaydory_maplewoodprinia import checked, first_minimum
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

SEEDS = range(392101001, 392101009)


def reduced(data, core, init, k, dense=False):
    # k counts completed answers. The service response stays at its original index in data[3].
    w, p = init
    n = len(w)
    assert k.shape == (n,) and k.min() >= 0 and k.max() <= 20
    mass = w.clone()
    early = k == 0
    mass[early] = 0
    mass[early, 0] = 1
    ix, j = (mass > 0).nonzero(as_tuple=True)
    initial = p[ix, j]
    if early.any():
        initial[early[ix]] = (w[early, :, None, None, None] * p[early]).sum(1)
    left = (
        initial.sum(2)[:, None]
        * initial.new_tensor(arena.base.MASS)[None, :, None, None]
    )
    right = arena.norm(initial, 2)
    hashes = []
    rows = []
    out = []
    for t in range(data[3].shape[1]):
        ix, j = (mass > 0).nonzero(as_tuple=True)
        rows.append(len(ix))
        assert len(ix) == n + 5 * int((t < k).sum())
        left, right, like, pred = arena.step(data, t, ix, core, left, right, dense)
        assert like.min() > 0
        mass[ix, j] *= like
        mass = normalize(mass)
        result = pred.new_zeros(n, 4).index_add_(0, ix, pred * mass[ix, j, None])
        collapse = k == t + 1
        if collapse.any():
            take = collapse[ix]
            q = mass[collapse]
            assert torch.equal(j[take].view(-1, 6), torch.arange(6).expand(len(q), 6))
            l, r = project_mixture(
                q,
                left[take].unflatten(0, (-1, 6)),
                right[take].unflatten(0, (-1, 6)),
                dense,
            )
            root = take & (j == 0)
            left[root], right[root] = l, r
            mass[collapse] = 0
            mass[collapse, 0] = 1
            retain = mass[ix, j] > 0
            left, right = left[retain], right[retain]
        assert len(left) == int((mass > 0).sum())
        out.append(result)
        hashes.append(fingerprint(left, right, mass, result))
    return torch.stack(out, 1), hashes, rows


def panel(data, core, init):
    n = len(init[0])
    results = []
    for count in range(20):
        stop = torch.full((n,), count)
        ans, _, rows = reduced(data, core, init, stop)
        assert sum(rows) == n * (20 + 5 * count)
        results.append(ans)
    table = torch.stack(results, 1)
    for k in range(20):
        checked(table[:, k, : k + 1], table[:, -1, : k + 1])
    return table


class Fixed:
    name = "fixed"

    def fit(self, init, candidates, gold):
        labels = torch.nn.functional.one_hot(gold.long(), 4).to(candidates.dtype)
        losses = (candidates - labels[:, None]).square().sum(-1).mean(-1)
        self.index = first_minimum(losses.mean(0))
        leave = []
        for b in range(len(losses) // 8):
            keep = torch.arange(len(losses)) // 8 != b
            if keep.any():
                leave.append(first_minimum(losses[keep].mean(0)))
        return {
            "index": self.index,
            "leave": leave,
            "objective": losses.mean(0).tolist(),
        }

    def predict(self, init):
        return torch.full((len(init[0]),), self.index)

    def controls(self, init):
        return {}


def grid(data, core, init, policy, checks, original):
    candidates = panel(data, core, init)
    n = len(checks)
    fallback = torch.tensor([c[0] + 1 for c in checks])
    checked(candidates[torch.arange(n), fallback], original)

    def fit(gold):
        report = policy.fit(init, candidates, gold)
        return dict(w=init[0].tolist(), panel=candidates.tolist(), **report)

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
    ix = torch.arange(len(calls))
    k = policy.predict(init)
    pred, states, rows = reduced(data, core, init, k)
    full, _, other = reduced(data, core, init, k, True)
    assert rows == other
    errors = [checked(pred, full)]
    out = {"updated": pred, "updated_external": full}
    pooled = list(data)
    pooled[0] = (w[:, :, None, None, None] * p).sum(1)
    out["matched"] = blocks.b.forward(pooled, core, "full", 0)
    out["separate"] = old.compact(data, core, w[:, None], p[:, None])[0][:, 0]
    out["initial"] = reduced(data, core, init, torch.zeros_like(k))[0]
    near = torch.arange(20)[None, :] <= k[:, None]
    errors.append(checked(pred[near], out["separate"][near]))
    errors.append(checked(out["initial"][:, 0], out["matched"][:, 0]))
    info = {"w": w.tolist(), "stops": k.tolist(), "states": states, "rows": rows}
    if main:
        candidates = panel(data, core, init)
        fallback = torch.tensor([c[0] + 1 for c in calls])
        for v, q in (
            (original, candidates[ix, fallback]),
            (pred, candidates[ix, k]),
            (out["separate"], candidates[:, 19]),
            (out["initial"], candidates[:, 0]),
        ):
            errors.append(checked(v, q))
        info["panel"] = candidates.tolist()
        for name, cuts in policy.controls(init).items():
            out[name] = candidates[ix, cuts]
        for t in range(1, 21):
            sub = arena.cut(data, ix, t)
            a0, s0, r0 = reduced(sub, core, init, k)
            assert s0 == states[:t] and r0 == rows[:t] and torch.equal(a0, pred[:, :t])
    info["gap"] = max(errors)

    def restore(records):
        def rebuild(raw, dense=False):
            revised = prior(raw, coef)
            cuts = policy.predict(revised)
            return (*reduced(data, core, revised, cuts, dense), cuts)

        corrected = [flip(r[0], r[1]) for r in records]
        ans, h, cost, stops = rebuild(corrected)
        alt, _, count, cuts = rebuild(corrected, True)
        assert cost == count and torch.equal(stops, cuts)
        checked(ans, alt)
        for raw, target, sig, when, budget in (
            (public, pred, states, k, rows),
            (corrected, ans, h, stops, cost),
        ):
            q, s, n, wanted = rebuild(raw)
            assert (
                s == sig
                and n == budget
                and torch.equal(wanted, when)
                and torch.equal(q, target)
            )
        info.update(corrected=h, repair_stops=stops.tolist(), repair_rows=cost)
        return ans

    return out, info, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Fixed()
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
