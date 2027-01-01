"""Learn which rule to apply to recurrent, evidence-dependent wiring changes."""

import json

import rtm_repair_memodaydory_citrusbaytern as arena
import torch
from rtm_repair_memodaydory_cedarcoastibis import (
    Revision as Original,
)
from rtm_repair_memodaydory_cedarcoastibis import (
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

SEEDS = range(398501001, 398501009)


def execute(
    policy, data, core, init, calls, mode, dense=False, separate=False, ledger=None
):
    mass, p = init
    when = torch.tensor([v[0] for v in calls])
    live = mass > 0
    p = p.flatten(0, 1)
    base = arena.base
    shift = arena.state
    prior_mode = p.new_tensor(base.MASS)[None, :, None, None]
    left = p.sum(2)[:, None] * prior_mode
    right = arena.norm(p, 2)
    scale, lag, fade = p.new_tensor(core[:3]).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    rows = []
    tape = []
    hashes = []
    chosen = torch.zeros_like(when)
    for t in range(data[3].shape[1]):
        confirm = when == t
        idx, hyp = live.nonzero(as_tuple=True)
        rows.append(len(idx))
        obs, mask, tab = [data[j][idx, t] for j in (3, 4, 5)]
        signs = data[1][idx, t + 2 : t + 5, 40].flip(-1)
        incoming = right
        basic = shift.compact_step(left, right, data[7][idx, t])[2]
        if dense:
            u = left.unsqueeze(3) * right.unsqueeze(1) * obs[:, None]
            z = u.sum((1, 2, 3, 4))
            full = u / z[:, None, None, None, None]
            post, raw = full.sum(3), full.sum(1)
            right = arena.norm(raw, 2)
        else:
            post, right, z = shift.compact_step(left, right, obs)
            raw = post.sum(1).unsqueeze(2) * right
        assert z.min() > 0 and (z <= basic + EPS).all()
        answer = base.answers(raw, mask, tab)
        w = torch.zeros_like(mass)
        w[idx, hyp] = mass[idx, hyp] * basic
        before = normalize(w)
        w[idx, hyp] = mass[idx, hyp] * z if dense else before[idx, hyp] * (z / basic)
        after = normalize(w)
        panel = answer.new_zeros(len(mass), 6, 4)
        panel[idx, hyp] = answer
        out = (panel * after[..., None]).sum(1)
        # Only after the response and its readout are fixed does policy affect motion.
        take = confirm[idx]
        if confirm.any():
            ids = confirm.nonzero().flatten()
            b, a = before[ids], after[ids]
            if isinstance(mode, int):
                option = torch.full_like(ids, mode)
            else:
                assert mode == "post"
                x = features([calls[int(i)] for i in ids], b, a)
                option = policy.choose(x)[:, 0]
            assert torch.equal(
                hyp[take].view(-1, 6), torch.arange(6).expand(len(ids), 6)
            )
            chosen[ids] = option
        rate = policy.local(incoming, right, chosen[idx])
        departure = right * rate
        assert (departure.sum(2) - 0.1).abs().max() < 1.0e-10
        conditional = right - departure + shift.neighbor(departure)
        if ledger is not None:
            use = when[idx] <= t
            ledger.append(
                {
                    "id": idx[use].tolist(),
                    "h": hyp[use].tolist(),
                    "values": torch.stack(
                        [incoming[use], right[use], rate[use], conditional[use]], 1
                    ).tolist(),
                }
            )

        now = post.sum((2, 3))
        old = left.sum((2, 3))
        info = torch.stack(
            [
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - old).abs().sum(1),
            ],
            1,
        )
        reset = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[:, None, None, None]
        edge = base.switches(left, scale, lag, signs)[..., None].expand(-1, -1, -1, 2)
        if dense:
            blend = (
                full * (1 - reset[..., None])
                + full.sum(1, keepdim=True) * prior_mode[..., None] * reset[..., None]
            )
            send = blend * rate[:, None]
            moved = (
                blend - send + shift.redistribute(send, z.new_ones((len(z), 2)), True)
            )
            assert (moved.sum(3) - blend.sum(3)).abs().max() < 1.0e-10
            kernel = torch.where(
                torch.eye(2, dtype=torch.bool), 1 - edge[..., None], edge[..., None]
            )
            nxt = torch.einsum("bcswi,bcsij->bcswj", moved, kernel)
            left, right = nxt.sum(3), arena.norm(nxt.sum(1), 2)
        else:
            blend = post * (1 - reset) + post.sum(1, keepdim=True) * prior_mode * reset
            moved = conditional
            left, right = shift.transport(blend, moved, edge)
        mass = after.clone()
        if confirm.any() and not separate:
            u, v = project_mixture(
                after[confirm],
                left[take].unflatten(0, (-1, 6)),
                right[take].unflatten(0, (-1, 6)),
                dense,
            )
            slot = take & (hyp == 0)
            left[slot], right[slot] = u, v
            mass[confirm] = 0.0
            mass[confirm, 0] = 1.0
        keep = mass[idx, hyp] > 0
        left, right = left[keep], right[keep]
        live = mass > 0
        assert len(left) == int(live.sum())
        tape.append((out, before, after, after))
        hashes.append(fingerprint(left, right, mass, live, out))
    return (
        tuple(torch.stack(series, 1) for series in zip(*tape, strict=True)),
        hashes,
        rows,
    )


class Revision(Original):
    name = "recurring"

    def writes(self, b, a):
        return a[:, None, :].expand(-1, 5, -1)

    def local(self, incoming, right, rule):
        mode = rule[:, None, None, None]
        decline = right + EPS < incoming
        peak = right > 0.1 + EPS
        priority = torch.where(
            mode == 1,
            decline,
            torch.where(mode == 2, ~decline, torch.where(mode == 3, peak, ~peak)),
        )
        m = (priority * right).sum(2, keepdim=True)
        n = ((~priority) * right).sum(2, keepdim=True)
        rate = torch.where(
            priority,
            0.1 / m.clamp_min(0.2),
            (0.1 - m / 2).clamp_min(0) / n.clamp_min(0.8),
        )
        rate = torch.where(mode == 0, torch.full_like(rate, 0.1), rate)
        assert (
            rate.min() >= 0
            and rate.max() <= 0.5
            and ((rate * right).sum(2) - 0.1).abs().max() < 1.0e-10
        )
        return rate

    def grid(self, data, core, init, calls):
        when = torch.tensor([v[0] for v in calls])
        ix = torch.arange(len(calls))
        mask = torch.arange(20)[None, :] <= when[:, None]
        panel, joint, basic = six(data, core, init)
        rows = []
        for k in range(5):
            (p, b, a, _), _, _ = execute(self, data, core, init, calls, k)
            direct = execute(self, data, core, init, calls, k, True, True)[0][0]
            checked(p[ix, when + 1], direct[ix, when + 1])
            if k:
                checked(p[mask], rows[0][:, 0][mask])
                checked(direct[mask], p[mask])
            else:
                before, after = b[ix, when], a[ix, when]
                checked(direct, read(when, p, panel, joint, after))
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

    log = [] if arm == "memory" else None

    def verified(start, journal=None):
        small, h, rows = execute(
            policy, data, core, start, calls, "post", ledger=journal
        )
        dense, _, other = execute(policy, data, core, start, calls, "post", True)
        assert rows == other
        check(small[0], dense[0])
        errors.extend(
            float((l - r).abs().max())
            for l, r in zip(small[1:], dense[1:], strict=True)
        )
        return small, h, rows, dense[0]

    trace, h, rows, external = verified(init, log)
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
        "ledger": log,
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
