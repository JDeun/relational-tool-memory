"""Test if agreement on an answer masks disagreement about its wiring."""

import json

import rtm_repair_memodaydory_citrusbaytern as arena
import torch
from rtm_repair_memodaydory_cedarcoastibis import (
    Revision as Original,
)
from rtm_repair_memodaydory_cedarcoastibis import (
    best,
    features,
    fit_selector,
)
from rtm_repair_memodaydory_hawthornbaykite import direct as six
from rtm_repair_memodaydory_hawthornbaykite import flip, normalize, read
from rtm_repair_memodaydory_laurelbanktern import fingerprint, project_mixture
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
    counts,
    crossed,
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

SEEDS = range(400101001, 400101009)


def execute(policy, data, core, init, calls, mode, dense=False, route="P", ledger=None):
    mass, p = init
    when = torch.tensor([v[0] for v in calls])
    live = mass > 0
    p = p.flatten(0, 1)
    left = p.sum(2)[:, None] * p.new_tensor(arena.base.MASS)[None, :, None, None]
    right = arena.norm(p, 2)
    rows, tape, hashes = [], [], []
    chosen = torch.zeros_like(when)
    feats = p.new_zeros((len(when), 12))
    for t in range(data[3].shape[1]):
        confirm = when == t
        idx, hyp = live.nonzero(as_tuple=True)
        rows.append(len(idx))
        basic = arena.state.compact_step(left, right, data[7][idx, t])[2]
        if route == "O":
            # Only the readout sees the altered prior. The recurrent state is untouched.
            scratch = policy.correct(right, chosen[idx])
            tmp, cond, _ = arena.state.compact_step(left, scratch, data[3][idx, t])
            transient = arena.base.answers(
                tmp.sum(1).unsqueeze(2) * cond, data[4][idx, t], data[5][idx, t]
            )
        left, right, z, answer = arena.step(data, t, idx, core, left, right, dense)
        assert z.min() > 0 and (z <= basic + EPS).all()
        w = torch.zeros_like(mass)
        w[idx, hyp] = mass[idx, hyp] * basic
        before = normalize(w)
        w[idx, hyp] = mass[idx, hyp] * z if dense else before[idx, hyp] * (z / basic)
        mass = normalize(w)
        panel = answer.new_zeros(len(mass), 6, 4)
        panel[idx, hyp] = answer
        out = (panel * mass[..., None]).sum(1)
        if route == "O":
            use = when[idx] < t
            assert (hyp[use] == 0).all()
            out[idx[use]] = transient[use]
        after = mass.clone()
        if confirm.any():
            ids = confirm.nonzero().flatten()
            take = confirm[idx]
            assert torch.equal(
                hyp[take].view(-1, 6), torch.arange(6).expand(len(ids), 6)
            )
            b, a = before[ids], after[ids]
            l = left[take].unflatten(0, (-1, 6))
            r = right[take].unflatten(0, (-1, 6))
            u, v = project_mixture(a, l, r, dense)
            weights = a[:, :, None, None] * l.sum(2)
            alpha = arena.norm(weights, 1)
            diff = (r - v[:, None]).square()
            spread = (weights.unsqueeze(3) * diff).sum((1, 2, 3, 4))
            ambiguity = (a[..., None] * (panel[ids] - out[ids, None]).square()).sum(
                (1, 2)
            )
            x = features([calls[int(i)] for i in ids], b, a)
            feats[ids] = torch.cat((x, spread[:, None], ambiguity[:, None]), 1)
            if isinstance(mode, int):
                option = torch.full_like(ids, mode)
            elif isinstance(mode, torch.Tensor):
                option = mode[ids]
            else:
                assert mode == "post"
                option = policy.choose(feats[ids])[:, 0]
            chosen[ids] = option
            if route == "S":
                right[take] = policy.correct(
                    r.flatten(0, 1), option.repeat_interleave(6)
                )
            else:
                if route == "P":
                    updated = policy.correct(v, option)
                elif route == "Q":
                    local = policy.correct(
                        r.flatten(0, 1), option.repeat_interleave(6)
                    ).reshape_as(r)
                    updated = project_mixture(a, l, local, dense)[1]
                elif route == "T":
                    local = policy.power(
                        r.flatten(0, 1), option.repeat_interleave(6)
                    ).reshape_as(r)
                    updated = arena.norm((alpha.unsqueeze(3) * local).sum(1), 2)
                else:
                    assert route == "O"
                    updated = v
                assert updated.min() >= 0 and (updated.sum(2) - 1).abs().max() < 1.0e-10
                if ledger is not None:
                    for j, i in enumerate(ids):
                        ledger[int(i)] = [
                            weights[j].tolist(),
                            r[j].tolist(),
                            v[j].tolist(),
                            updated[j].tolist(),
                            panel[i].tolist(),
                        ]
                slot = take & (hyp == 0)
                left[slot], right[slot] = u, updated
                mass[confirm] = 0.0
                mass[confirm, 0] = 1.0
        keep = mass[idx, hyp] > 0
        left, right = left[keep], right[keep]
        live = mass > 0
        assert len(left) == int(live.sum())
        tape.append((out, before, after, after))
        hashes.append(fingerprint(left, right, mass, live, out, chosen))
    return (
        tuple(torch.stack(series, 1) for series in zip(*tape, strict=True)),
        hashes,
        rows,
        feats,
    )


class Revision(Original):
    name = "power"
    exponents = (1.0, 2.0, 0.5, 1.5, 0.75)

    def power(self, right, option):
        e = right.new_tensor(self.exponents)[option]
        return right.pow(e[:, None, None, None])

    def correct(self, right, option):
        x = arena.norm(self.power(right, option), 2)
        return torch.where((option == 0)[:, None, None, None], right, x)

    def learn(self, tables, gold):
        x = torch.stack([v[0] for v in tables], 1)
        panel = torch.stack([v[1] for v in tables], 2)
        assert panel.shape == (len(x), 5, 4, 5, 20, 4)
        scores = self.utility(panel, gold)
        gains = (scores - scores[..., :1]).transpose(1, 2).reshape(-1, 5, 5)
        self.weights = []
        for d in (12, 5):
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
        mask = torch.arange(20)[None, :] <= when[:, None]
        panel, joint, basic = six(data, core, init)
        repeated = ix.repeat_interleave(5)
        extended = [
            v[repeated] if j in (1, 3, 4, 5, 7) else None for j, v in enumerate(data)
        ]
        batch = tuple(v[repeated] for v in init)
        checks = [calls[i] for i in repeated.tolist()]
        mode = torch.arange(5).repeat(len(calls))
        rows = []
        for route in "PSQTO":
            (p, b, a, _), _, _, x = execute(
                self, extended, core, batch, checks, mode, route == "S", route
            )
            rank(p)
            grid = p.unflatten(0, (-1, 5))
            rows.append(grid)
            if route == "P":
                before, after = b[5 * ix, when], a[5 * ix, when]
                chosen = x[::5]
            assert (x - chosen[repeated]).abs().max() < 1.0e-10
            for k in range(5):
                checked(grid[:, k][mask], rows[0][:, 0][mask])
            checked(grid[ix, 0, when + 1], rows[0][ix, 0, when + 1])
        checked(rows[1][:, 0], read(when, rows[0][:, 0], panel, joint, after))
        for i, j in ((0, 4), (1, 2)):
            checked(rows[i][ix, :, when + 1], rows[j][ix, :, when + 1])
        return chosen, torch.stack(rows, 1), before, after, panel, joint, basic


def compare(data, core, coef, public, calls, policy, arm):
    init = prior(public, coef)
    ix = torch.arange(len(calls))
    when = torch.tensor([v[0] for v in calls])
    x, table, b, a, panel, joint, basic = policy.grid(data, core, init, calls)
    choice = policy.choose(x)
    pick, own, pre, pre_read = [choice[:, j] for j in (0, 1, 5, 6)]
    errors = []

    def check(p, q):
        errors.append(checked(p, q))

    ledger = [None] * len(calls)

    def verified(start, log=None):
        small, h, rows, f = execute(
            policy, data, core, start, calls, "post", ledger=log
        )
        dense, _, other, g = execute(policy, data, core, start, calls, "post", True)
        assert rows == other
        check(small[0], dense[0])
        errors.append(float((f - g).abs().max()))
        if log is not None:
            errors.append(float((f - x).abs().max()))
        errors.extend(
            float((l - r).abs().max())
            for l, r in zip(small[1:], dense[1:], strict=True)
        )
        return small, h, rows, dense[0]

    trace, h, rows, external = verified(init, ledger)
    p = trace[0]
    check(p, table[ix, 0, pick])
    written = trace[3][ix, when]
    errors.append(float((written - a).abs().max()))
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
    for j, name in enumerate(("early", "moment", "scratch"), 2):
        out[name] = table[ix, j, pick]
        out["own_" + name] = table[ix, j, choice[:, j]]
    info = {
        "states": h,
        "rows": rows,
        "rule": choice.tolist(),
        "before": b.tolist(),
        "after": a.tolist(),
        "ledger": ledger,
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
            truncated = [c if c[0] < t else [20] for c in calls]
            shortened, sig, cost, _ = execute(
                policy, sub, core, init, truncated, "post"
            )
            assert sig == h[:t] and cost == rows[:t]
            assert all(
                torch.equal(u, v[:, :t]) for u, v in zip(shortened, trace, strict=True)
            )

    def restore(records):
        raw = [flip(r[0], r[1]) for r in records]
        corrected, s, _, _ = verified(prior(raw, coef))
        for history, target, sig in ((public, trace, h), (raw, corrected, s)):
            q, d, _, _ = execute(
                policy, data, core, prior(history, coef), calls, "post"
            )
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

    for field in (
        "updated",
        "read_only",
        "direct_policy",
        "precommit",
        "pre_read",
        "early",
        "own_early",
        "moment",
        "own_moment",
        "scratch",
        "own_scratch",
    ):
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
