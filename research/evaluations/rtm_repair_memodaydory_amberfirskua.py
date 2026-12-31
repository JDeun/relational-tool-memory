"""Select movement strength by cumulative loss on unseen training wirings."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_cloudberryauk import (
    crossed,
)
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

SEEDS = range(384501001, 384501009)


import rtm_repair_memodaydory_heathbaypipit as paired
from rtm_repair_memodaydory_heathbaypipit import Gain, run

GRID = (0.1, 0.2, 0.4, 0.6)


def interpolate(forks, m):
    ratio = m / 0.6
    result = []
    for path in forks:
        projected = []
        for t, (evidence, p), (b, q) in path:
            left, right = evidence * (1 - ratio), b * ratio
            z = left + right
            r = [(left * v + right * w) / z for v, w in zip(p, q, strict=True)]
            projected.append([t, [evidence, p], [z, r]])
        result.append(projected)
    return result


def fit_one(m, events, branches, gold, subset):
    model = Gain()
    model.high = m
    model.fit_branches(
        [events[i] for i in subset], [branches[i] for i in subset], gold[subset]
    )
    return model


def held_out(policy, data, core, init, seen, events, forks, gold):
    size = len(events)
    assert size in (8, 64)
    indices = list(range(size))
    all_preds = []
    models = []
    for m in GRID:
        branches = interpolate(forks, m)
        folds = []
        probs = []
        for ids in np.split(np.arange(size), 8):
            other = [i for i in indices if i not in ids]
            model = fit_one(m, events, branches, gold, other)
            idx = torch.tensor(ids)
            rows = arena.cut(data, idx, 20)
            rows[7] = data[7][idx]
            p, _, charges, log = run(
                rows, core, tuple(x[idx] for x in init), seen[idx], model, "updated"
            )
            rank(p)
            probs.append(p)
            folds.append(
                {"held": idx.tolist(), "fit": model.cut, "events": log, "rows": charges}
            )
        joined = torch.cat(probs)
        loss = float(
            (joined - torch.nn.functional.one_hot(gold.long(), 4))
            .square()
            .sum(-1)
            .mean()
        )
        all_preds.append({"m": m, "folds": folds, "p": joined.tolist(), "loss": loss})
        models.append(fit_one(m, events, branches, gold, indices))
    best = min(v["loss"] for v in all_preds)
    index = next(i for i, row in enumerate(all_preds) if row["loss"] <= best + 1.0e-12)
    policy.cut = models[index].cut
    policy.high = GRID[index]
    policy.comparisons = {"small": models[1], "wide": models[3]}
    logs = {
        "raw": forks,
        "models": [q.cut for q in models],
        "scores": all_preds,
        "choice": index,
    }
    return logs, interpolate(forks, policy.high)


def compare(data, core, coef, public, calls, policy, main, original):
    pred, record, restore = paired.compare(
        data, core, coef, public, calls, policy, main, original
    )
    if main:
        init = prior(public, coef)
        when = torch.tensor([c[0] for c in calls])
        seen = torch.arange(20)[None, :] == when[:, None]
        logs = {}
        for key, model in policy.comparisons.items():
            for tag in ("updated", "first", "last"):
                label = key + "_" + tag
                p, _, cost, log = run(data, core, init, seen, model, tag)
                q, _, other, _ = run(data, core, init, seen, model, tag, True)
                assert cost == other == record["rows"] and agree(p, q) < 1.0e-10
                assert (
                    agree(
                        original[torch.arange(20)[None, :] <= when[:, None] + 1],
                        p[torch.arange(20)[None, :] <= when[:, None] + 1],
                    )
                    < 1.0e-10
                )
                if model.high == policy.high:
                    assert torch.equal(p, pred[tag]) and log == record["log"][tag]
                pred[label] = p
                logs[label] = log
        record["cross"] = logs
    return pred, record, restore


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
            home = seen
            forks = [[] for _ in checks]
            trace, _, costs, events = run(
                data, core, init, seen, policy, "constant", probes=forks
            )
            assert rows == costs and agree(trace, small[0]) < 1.0e-10

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    cv, forks = held_out(
        policy, groups["reference"], core, init, home, events, forks, gold
    )
    cuts = policy.cut
    hit = scores(pred, gold)
    fitted = selector.fit(x, hit)
    return {
        "rule": policy.name,
        "cuts": cuts,
        "cv": cv,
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


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Gain()
    policy.high = 0.6
    policy.name = "crossfit"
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
