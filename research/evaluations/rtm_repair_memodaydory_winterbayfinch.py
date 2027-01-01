"""Select a query and a subsequent write from first-trigger features."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_alderfernshrike import (
    mixture,
)
from rtm_repair_memodaydory_alderfernshrike import (
    stream as unweighted,
)
from rtm_repair_memodaydory_cloudberryauk import crossed
from rtm_repair_memodaydory_goldcedarheron import Feedback, stream
from rtm_repair_memodaydory_laurelbanktern import (
    flip,
)
from rtm_repair_memodaydory_mapleleafgannet import Four
from rtm_repair_memodaydory_maplewoodprinia import checked
from rtm_repair_memodaydory_sageharborwren import (
    ARMS,
    PLANS,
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
    first_best,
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

SEEDS = range(396101001, 396101009)


TWO = (0, 1, 0, 0, 0, 0, 0, 0, 0)
JOINT = tuple(range(9))


class Delayed:
    def __init__(self, policy, calls):
        self.weights = policy.weights
        self.policy = policy
        self.confirm = torch.tensor([c[0] for c in calls])
        self.t = 0

    def rate(self, rule, alpha, gain, now, factor, info):
        value = self.policy.rate(rule, alpha, gain, now, factor, info)
        result = value * (self.t >= self.confirm).to(alpha.dtype)
        self.t += 1
        return result


class Joint:
    name = "joint"

    def rate(self, rule, alpha, gain, now, factor, info):
        change = (now * (factor - 1).abs()).sum(1)
        keep = (info[:, 3] + 1.0e-12 >= change).to(alpha.dtype)
        options = torch.stack(
            [
                torch.zeros_like(alpha),
                torch.ones_like(alpha),
                torch.full_like(alpha, 0.5),
                alpha,
                keep,
            ],
            1,
        )
        return options.gather(1, rule[:, None]).squeeze(1)

    def play(self, data, core, start, group, calls, rule, **opts):
        return stream(data, core, start, group, Delayed(self, calls), rule, **opts)

    def panel(self, data, core, start, calls):
        rows = []
        limit = (
            torch.tensor([c[0] for c in calls])[:, None] >= torch.arange(20)[None, :]
        )
        for g in (TWO, JOINT):
            draws = []
            for k in range(5):
                rule = torch.full((len(calls),), k, dtype=torch.long)
                pred = self.play(data, core, start, g, calls, rule)[0]
                if k:
                    checked(pred[limit], draws[0][limit])
                rank(pred)
                draws.append(pred)
            rows.append(torch.stack(draws, 1))
        return torch.stack(rows, 1)

    def utility(self, panels, gold):
        y = torch.nn.functional.one_hot(gold.long(), 4).to(panels.dtype)
        return -(panels - y[:, None, None, None]).square().sum((-1, -2))

    def learn(self, x, tables, gold):
        panels = torch.stack(tables, 2)
        assert panels.shape == (len(x), 2, 4, 5, 20, 4)
        scores = self.utility(panels, gold).numpy().reshape(len(x), 2, 20)
        delta = scores - scores[:, :, :1]
        self.matrix = np.stack(
            [
                np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ d)
                for d in delta.transpose(1, 0, 2)
            ]
        )
        return {
            "panel": panels.tolist(),
            "matrix": self.matrix.tolist(),
            "scores": scores.tolist(),
        }

    def decision(self, f):
        totals = np.einsum("i,aij->aj", np.asarray(f), self.matrix).reshape(2, 4, 5)
        by_plan = totals.max(2).tolist()
        plans = [int(first_best(q)) for q in by_plan]
        rules = [int(first_best(totals[j, k])) for j, k in enumerate(plans)]
        read = [int(first_best(s[:, 0])) for s in totals]
        return by_plan, plans, rules, read

    def predict(self, f):
        return self.decision(f)[0]


def fit_selector(first, n, coef, core, clock, selector, policy):
    groups, sealed, records, locked, signals, paths, _, _ = previous.acquire(
        first + 40000, n, coef, core, clock
    )
    fixed = [prefix(p, e) for p, e in zip(paths, signals, strict=True)]
    x = np.array([f for _, f in fixed])
    init = prior([r[0] for r in records], coef)
    pred = []
    cost = []
    panels = []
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
        panels.append(policy.panel(data, core, mixture(init), checks))

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    calibration = policy.learn(x, panels, gold)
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


def compare(data, core, coef, public, calls, policy, arm):
    w, p = init = prior(public, coef)
    start = mixture(init)
    main = arm == "memory"
    g = TWO
    rule = policy.selected[:, 0]
    ix = torch.arange(len(calls))
    errors = []

    def verified(initial, ledger=None):
        answer, states, tape = policy.play(
            data, core, initial, g, calls, rule, retain=True, log=ledger
        )
        reference, _, ref = policy.play(
            data, core, initial, g, calls, rule, dense=True, retain=True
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
        return policy.play(data, core, start, group, calls, mode, invert=invert)[0]

    out["matched"] = blocks.b.forward(pooled, core, "full", 0)
    out["separate"] = old.compact(data, core, w[:, None], p[:, None])[0][:, 0]
    out["initial"] = execute((0,) * 9)
    out["mislinked"] = execute(invert=True)
    out["read_only"] = execute(mode=torch.zeros_like(rule))
    out["full_write"] = execute(mode=torch.ones_like(rule))
    out["trained_write"] = execute(mode=torch.full_like(rule, 3))
    out["direct_policy"] = execute(JOINT)
    out["direct_reference"] = execute(JOINT, policy.selected[:, 1])
    out["unweighted"] = unweighted(data, core, start, g)[0]
    out["fixed_four"] = execute(Four().options()[0])
    proxy = Feedback()
    proxy.weights = policy.weights
    for key, ratio, mode in (
        ("calculated", 1.0, "trained"),
        ("calculated_read", 0.0, "zero"),
    ):
        out[key] = a.r.forward(pooled, core, policy.weights, "stateless", ratio)
        errors.append(
            checked(out[key], stream(data, core, start, JOINT, proxy, mode)[0])
        )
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
        "rule": rule.tolist(),
        "rows": [len(ix)] * 20,
    }
    limit = torch.arange(20)[None, :] <= torch.tensor([c[0] for c in calls])[:, None]
    errors.append(checked(pred[limit], out["read_only"][limit]))
    if arm in PLANS:
        table = policy.panel(data, core, start, calls)
        errors.append(checked(pred, table[ix, 0, rule]))
        errors.append(checked(out["direct_policy"], table[ix, 1, rule]))
        errors.append(
            checked(out["direct_reference"], table[ix, 1, policy.selected[:, 1]])
        )
        errors.append(checked(out["calculated_read"], table[:, 1, 0]))
        info["panel"] = table.tolist()
    if main:
        info["ledger"] = torch.stack(logs, 1).tolist()
        for t in range(1, 21):
            sub = arena.cut(data, ix, t)
            q, h, _ = policy.play(sub, core, start, g, calls, rule, retain=True)
            assert h == states[:t] and torch.equal(q, pred[:, :t])

    def restore(records):
        raw = [flip(r[0], r[1]) for r in records]
        adj = mixture(prior(raw, coef))
        corrected, h, _ = verified(adj)
        for history, target, sig in ((public, pred, states), (raw, corrected, h)):
            stage = mixture(prior(history, coef))
            q, s, _ = policy.play(data, core, stage, g, calls, rule, retain=True)
            assert sig == s and torch.equal(target, q)
        info.update(corrected=h, gap=max(errors))
        return corrected

    info["gap"] = max(errors)
    return out, info, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Joint()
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
        first, n, coef, core, clock, policy
    )
    decisions = [policy.decision(item[1]) for item in picked]
    assert all(
        dec[:2] == tuple(p[2:]) for dec, p in zip(decisions, picked, strict=True)
    )
    policy.selected = torch.tensor([v[2] for v in decisions])
    oldpicks = [[int(first_best(q)) for q in selector.predict(v[1])] for v in picked]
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
            v, changes[key], _ = compare(data, core, coef, public, calls, policy, key)
            mixed[key]["predictions"].update({k: p.tolist() for k, p in v.items()})
            continue
        action = forward(
            data, core, coef, public, calls, design, pred, errors, options[key]
        )
        v, changes[key], redo = compare(data, core, coef, public, calls, policy, key)
        pred.update(v)
        if key == "memory":
            recover = redo
            online = torch.stack(reader.trace, 1)
            assert torch.equal(online, pred["memory"])
            pred["memory"] = online
        assert max(errors) < 1.0e-10
        frozen[key] = pred, calls, errors, action, x[..., 10].tolist()
    query = frozen["memory"][0]

    def gather(choices, label):
        def at(i, k):
            if k == 0:
                return frozen["reference"][0][label][i]
            return query["memory"].new_tensor(mixed[PLANS[k]]["predictions"][label][i])

        return torch.stack([at(i, k) for i, k in enumerate(choices)])

    for j, name in enumerate(("memory", "adjust")):
        query["paired_" + name] = gather([k[j] for k in oldpicks], name)
    for j, name in enumerate(("read_only", "calculated_read")):
        query["own_" + name] = gather([k[3][j] for k in decisions], name)
    checked(query["updated"], gather([p[3][0] for p in picked], "updated"))
    checked(
        query["updated"].new_tensor(
            mixed["self_direct"]["predictions"]["direct_reference"]
        ),
        gather([p[3][1] for p in picked], "direct_reference"),
    )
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
        actions=[p[2:] for p in decisions],
        paired=oldpicks,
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
