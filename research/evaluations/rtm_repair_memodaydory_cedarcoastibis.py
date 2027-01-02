"""Choose how to revise past events only when the actual, selected answer arrives."""

import json

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_copperelmwren as previous
import torch
from rtm_repair_memodaydory_hawthornbaykite import direct as six
from rtm_repair_memodaydory_hawthornbaykite import flip, normalize, read
from rtm_repair_memodaydory_maplewoodprinia import checked
from rtm_repair_memodaydory_sageharborwren import (
    ARMS,
    EPS,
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
    crossed,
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

SEEDS = range(398101001, 398101009)


def features(calls, b, a):
    time, cell, bit, prob = b.new_tensor([c[:4] for c in calls]).T
    return torch.stack(
        [
            time / 20,
            cell / 2,
            torch.ones_like(time),
            b[:, 0],
            b[:, 1],
            bit,
            prob,
            a[:, 0],
            a[:, 1],
            (a - b).abs().sum(1) / 2,
        ],
        1,
    )


def best(scores):
    return (scores >= scores.amax(-1, keepdim=True) - EPS).long().argmax(-1)


class AtAnswer:
    """The compact filter calls select only on rows confirmed at this instant."""

    def __init__(self, policy, seen, calls, mode):
        self.policy, self.calls, self.mode = policy, calls, mode
        self.steps = iter([v.nonzero().flatten() for v in seen.T if v.any()])

    def select(self, b, a):
        ix = next(self.steps)
        assert len(ix) == len(b)
        if isinstance(self.mode, int):
            rule = torch.full_like(ix, self.mode)
        else:
            x = features([self.calls[int(i)] for i in ix], b, a)
            assert self.mode == "post"
            rule = self.policy.choose(x)[:, 0]
        return self.policy.writes(b, a)[torch.arange(len(ix)), rule]


def execute(policy, data, core, init, calls, mode, dense=False):
    when = torch.tensor([c[0] for c in calls])
    seen = torch.arange(data[3].shape[1])[None, :] == when[:, None]
    chooser = AtAnswer(policy, seen, calls, mode)
    values = compact(data, core, init, seen, chooser, dense)
    assert next(chooser.steps, None) is None
    return values


class Revision:
    name = "hypotheses"

    def writes(self, b, a):
        one = a.clone()
        one[:, :2] = 0.0
        all_or_none = a.clone()
        all_or_none[:, 2:] = 0.0
        return torch.stack(
            [a, b, normalize(one), normalize(all_or_none), normalize(a.sqrt())], 1
        )

    def utility(self, panels, gold):
        y = torch.nn.functional.one_hot(gold.long(), 4).to(panels.dtype)
        return -(panels - y[:, None, None, None]).square().sum((-1, -2))

    def learn(self, tables, gold):
        x = torch.stack([v[0] for v in tables], 1)
        panel = torch.stack([v[1] for v in tables], 2)
        assert panel.shape == (len(x), 2, 4, 5, 20, 4)
        scores = self.utility(panel, gold)
        gains = (scores - scores[..., :1]).transpose(1, 2).reshape(-1, 2, 5)
        self.weights = []
        for d in (10, 5):
            u = x[:, :, :d].reshape(-1, d)
            self.weights.append(
                torch.stack(
                    [
                        torch.linalg.solve(u.T @ u + 4 * torch.eye(d), u.T @ v)
                        for v in gains.unbind(1)
                    ]
                )
            )
        return {
            "matrix": [v.tolist() for v in self.weights],
            "features": x.tolist(),
            "panel": panel.tolist(),
            "before": [v[2].tolist() for v in tables],
            "after": [v[3].tolist() for v in tables],
            "scores": scores.tolist(),
        }

    def choose(self, x):
        return torch.cat(
            [
                best(torch.einsum("nd,adk->nak", x[:, : w.shape[1]], w))
                for w in self.weights
            ],
            1,
        )

    def grid(self, data, core, init, calls):
        when = torch.tensor([v[0] for v in calls])
        ix = torch.arange(len(calls))
        prefix = torch.arange(20)[None, :] <= when[:, None]
        panel, joint, basic = six(data, core, init)
        rows = []
        for k in range(5):
            (p, b, a, q), _, _ = execute(self, data, core, init, calls, k)
            weights = q[ix, when]
            direct = read(when, p, panel, joint, weights)
            checked(p[ix, when + 1], direct[ix, when + 1])
            if k:
                checked(p[prefix], rows[0][:, 0][prefix])
            else:
                before, after = b[ix, when], a[ix, when]
            rank(p)
            rank(direct)
            rows.append(torch.stack([p, direct], 1))
        return (
            features(calls, before, after),
            torch.stack(rows, 2),
            before,
            after,
            panel,
            joint,
            basic,
        )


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
        panels.append(policy.grid(data, core, init, checks))

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    calibration = policy.learn(panels, gold)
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
    init = prior(public, coef)
    ix = torch.arange(len(calls))
    when = torch.tensor([v[0] for v in calls])
    x, table, b, a, panel, joint, basic = policy.grid(data, core, init, calls)
    choice = policy.choose(x)
    pick, own, pre, pre_read = choice.T
    errors = []

    def check(p, q):
        errors.append(checked(p, q))

    def verified(start):
        small, h, rows = execute(policy, data, core, start, calls, "post")
        dense, _, other = execute(policy, data, core, start, calls, "post", True)
        assert rows == other
        check(small[0], dense[0])
        errors.extend(
            float((l - r).abs().max())
            for l, r in zip(small[1:], dense[1:], strict=True)
        )
        return small, h, rows, dense[0]

    trace, h, rows, external = verified(init)
    p = trace[0]
    check(p, table[ix, 0, pick])
    writes = policy.writes(b, a)
    written = trace[3][ix, when]
    errors.append(float((written - writes[ix, pick]).abs().max()))
    out = {
        "updated": p,
        "updated_external": external,
        "read_only": table[ix, 1, pick],
        "direct_policy": table[ix, 1, own],
        "precommit": table[ix, 0, pre],
        "pre_read": table[ix, 1, pre_read],
        "baseline": table[:, 0, 0],
        "unrevised": table[:, 1, 0],
        "mislinked": execute(policy, data, core, (init[0], init[1].flip(1)), calls, 0)[
            0
        ][0],
    }
    for k in range(1, 5):
        out[f"write{k}"] = table[:, 0, k]
        out[f"read{k}"] = table[:, 1, k]
    info = {
        "states": h,
        "rows": rows,
        "rule": choice.tolist(),
        "before": b.tolist(),
        "after": a.tolist(),
        "q": written.tolist(),
        "x": x.tolist(),
        "initial": init[0].tolist(),
        "panel": table.tolist(),
        "six": panel.tolist(),
        "joint": joint.tolist(),
        "basic": basic.tolist(),
    }
    if arm == "memory":
        for t in range(1, 21):
            sub = arena.cut(data, ix, t)
            sub[7] = data[7][:, :t]
            shortened, sig, cost = execute(policy, sub, core, init, calls, "post")
            assert sig == h[:t] and cost == rows[:t]
            assert all(
                torch.equal(u, v[:, :t]) for u, v in zip(shortened, trace, strict=True)
            )

    def restore(records):
        raw = [flip(r[0], r[1]) for r in records]
        corrected, s, _, _ = verified(prior(raw, coef))
        for history, target, sig in ((public, trace, h), (raw, corrected, s)):
            q, d, _ = execute(policy, data, core, prior(history, coef), calls, "post")
            assert sig == d and all(
                torch.equal(u, v) for u, v in zip(target, q, strict=True)
            )
        info.update(
            corrected=s, corrected_q=corrected[3][ix, when].tolist(), gap=max(errors)
        )
        assert max(errors) < 1.0e-10
        return corrected[0]

    info["gap"] = max(errors)
    assert max(errors) < 1.0e-10
    return out, info, restore


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Revision()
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

    for field in ("updated", "read_only", "direct_policy", "precommit", "pre_read"):
        checked(query[field], gather([p[3][0] for p in picked], field))
        value = gather([p[3][1] for p in picked], field)
        checked(value.new_tensor(mixed["self_direct"]["predictions"][field]), value)
    checked(query["memory"], query["baseline"])
    checked(query["disabled"], query["unrevised"])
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
