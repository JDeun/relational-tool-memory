"""Decide whether to trust the record before compressing its possible repairs."""

import json

import torch
from rtm_repair_memodaydory_hawthornbaykite import arena, direct, flip, normalize, read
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
    fit_selector,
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

SEEDS = range(380301001, 380301009)


class Group:
    name = "group"

    def __init__(self, early=False, reverse=False):
        self.early, self.reverse = early, reverse

    def select(self, before, after):
        q = before if self.early else after
        keep = (q[:, 0] >= 0.5) ^ self.reverse
        mask = torch.arange(6)[None, :] == 0
        return normalize(q * (mask == keep[:, None]))


def update_state(data, core, coef, public, calls, rule, main, original, direct_pred):
    when = torch.tensor([c[0] for c in calls])
    idx = torch.arange(len(calls))
    seen = torch.arange(20)[None, :] == when[:, None]
    initial = prior(public, coef)
    trace, hashes, rows = compact(data, core, initial, seen, rule)
    ref, _, cost = compact(data, core, initial, seen, rule, True)
    assert rows == cost and sum(rows) == len(calls) * 20 + 5 * sum(
        c[0] + 1 for c in calls
    )
    errors = [
        agree(trace[0], ref[0]),
        agree(direct_pred, blocks.b.forward(data, core, "full", 0)),
    ]
    assert (
        max(float((u - v).abs().max()) for u, v in zip(trace[1:], ref[1:], strict=True))
        < 1.0e-10
    )
    before, after, q = [u[idx, when] for u in trace[1:]]
    assert torch.equal(q, rule.select(before, after))
    panel, joint, _ = direct(data, core, initial)
    six = read(when, trace[0], panel, joint, q)
    errors.append(agree(trace[0][idx, when + 1], six[idx, when + 1]))
    unchanged = torch.arange(20)[None, :] <= when[:, None]
    errors.append(agree(trace[0][unchanged], original[unchanged]))
    preds = {"updated": trace[0], "updated_external": ref[0], "retained": six}
    if main:
        for variant, other in [
            ("early_update", type(rule)(early=True)),
            ("reverse_update", type(rule)(reverse=True)),
        ]:
            preds[variant] = compact(data, core, initial, seen, other)[0][0]
        for t in range(1, 21):
            sub = arena.cut(data, idx, t)
            sub[7] = data[7][:, :t]
            cut, h, c = compact(sub, core, initial, seen[:, :t], rule)
            assert h == hashes[:t] and c == rows[:t]
            assert all(
                torch.equal(u[:, :t], v) for u, v in zip(trace, cut, strict=True)
            )
    for value in preds.values():
        rank(value)
    assert max(errors) < 1.0e-10
    logged = {
        "rows": rows,
        "gap": max(errors),
        "before": before.tolist(),
        "after": after.tolist(),
        "applied": q.tolist(),
        "hashes": hashes,
    }

    def restore(records):
        corrected = [flip(r[0], r[1]) for r in records]
        changed = prior(corrected, coef)
        repaired, rhash, rcost = compact(data, core, changed, seen, rule)
        dense = compact(data, core, changed, seen, rule, True)[0]
        assert agree(repaired[0], dense[0]) < 1.0e-10 and rcost == rows
        for origin, expected, h in [
            (public, trace, hashes),
            (corrected, repaired, rhash),
        ]:
            replay, rh, other = compact(data, core, prior(origin, coef), seen, rule)
            assert rh == h and other == rows
            assert all(torch.equal(x, y) for x, y in zip(expected, replay, strict=True))
        logged["corrected"] = rhash
        return repaired[0]

    return preds, logged, restore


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
def study(seeds, rule=None):
    if rule is None:
        rule = Group()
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
    fit = fit_selector(first, n, coef, core, clock, selector)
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
            v, changes[key], _ = update_state(
                data,
                core,
                coef,
                public,
                calls,
                rule,
                False,
                torch.tensor(mixed[key]["predictions"]["memory"], dtype=x.dtype),
                pred["adjust"],
            )
            mixed[key]["predictions"].update({k: p.tolist() for k, p in v.items()})
            continue
        action = forward(
            data, core, coef, public, calls, design, pred, errors, options[key]
        )
        v, changes[key], redo = update_state(
            data,
            core,
            coef,
            public,
            calls,
            rule,
            key == "memory",
            pred["memory"],
            pred["adjust"],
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
        method=rule.name,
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
