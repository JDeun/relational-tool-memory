"""Preserve cause and wiring dependence formed before bit projection."""

import json

import rtm_repair_memodaydory_citrusbaytern as arena
import torch
from rtm_repair_memodaydory_cedarcoastibis import features, fit_selector
from rtm_repair_memodaydory_hawthornbaykite import direct as six
from rtm_repair_memodaydory_hawthornbaykite import flip, normalize, read
from rtm_repair_memodaydory_laurelbanktern import fingerprint, project_mixture
from rtm_repair_memodaydory_maplewoodprinia import checked
from rtm_repair_memodaydory_oliveharborauk import Revision as Original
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

SEEDS = range(402701001, 402701009)


def ratio(x, y):
    return torch.where(y > 0, x / y.clamp_min(1e-100), 0.0)


def limits(p, b):
    return torch.minimum(p * (1 - b), b * (1 - p)), torch.minimum(
        p * b, (1 - p) * (1 - b)
    )


def coding(policy, u, v, option, mask=None):
    A, B = policy.events(u, v, option)
    if mask is not None:
        B = (
            (mask.long().unsqueeze(2) >> torch.arange(10)[None, None, :, None]) & 1
        ).to(v.dtype)
    p = (arena.norm(u, 1) * A).sum(1).clamp(0, 1)
    b = (v * B).sum(2).clamp(0, 1)
    return A, B, p, b


def relation(policy, option, u, v, l, r, alpha, mask=None):
    A, B, p, b = coding(policy, u, v, option, mask)
    g = (arena.norm(l, 2) * A[:, None]).sum(2)
    h = (r * B[:, None]).sum(3)
    delta = (alpha * (g - p[:, None]) * (h - b[:, None])).sum(1)
    pos, neg = limits(p, b)
    assert (delta - pos).max() < 1e-10 and (-delta - neg).max() < 1e-10
    delta = torch.minimum(pos, torch.maximum(-neg, delta))
    delta = delta * (option > 0)[:, None, None]
    strength = ratio(delta, torch.where(delta >= 0, pos, neg))
    return delta, strength, pos, neg


def factors(policy, u, v, option, delta, mask=None):
    A, B, p, b = coding(policy, u, v, option, mask)
    # Unnormalised signed components. Each sums to zero on its own axis.
    k = u * torch.where(A.bool(), ratio(1.0, p[:, None]), -ratio(1.0, 1 - p[:, None]))
    d = v * torch.where(
        B.bool(), ratio(delta, b).unsqueeze(2), -ratio(delta, 1 - b).unsqueeze(2)
    )
    return k, d


def advance(
    policy, data, t, ids, core, u, v, option, delta, whole=None, mask=None, dense=False
):
    obs, answer_mask, tab = [data[j][ids, t] for j in (3, 4, 5)]
    signs = data[1][ids, t + 2 : t + 5, 40].flip(-1)
    scale, lag, fade = u.new_tensor(core[:3]).sigmoid() * u.new_tensor([0.8, 0.8, 0.5])
    pi = u.new_tensor(arena.base.MASS)[None, :, None, None]
    edge = arena.base.switches(u, scale, lag, signs)[..., None].expand(-1, -1, -1, 2)
    independent, _, z = arena.state.compact_step(u, v, obs)
    assert z.min() > 0
    if dense:
        if whole is None:
            A, B, p, b = coding(policy, u, v, option, mask)
            den = torch.where(A.bool(), p[:, None], 1 - p[:, None]).unsqueeze(
                3
            ) * torch.where(B.bool(), b.unsqueeze(2), 1 - b.unsqueeze(2)).unsqueeze(1)
            sign = torch.where(A.unsqueeze(3) == B.unsqueeze(1), 1.0, -1.0)
            scale = 1 + ratio(sign * delta[:, None, :, None], den)
            whole = u.unsqueeze(3) * v.unsqueeze(1) * scale
        assert (whole.sum(3) - u).abs().max() < 1e-10
        assert (whole.sum(1) - u.sum(1).unsqueeze(2) * v).abs().max() < 1e-10
        assert whole.min() > -1e-10
        weighted = whole * obs[:, None]
        assert (weighted.flatten(1).sum(1) - z).abs().max() < 1e-10
        full = weighted / z[:, None, None, None, None]
        post, raw = full.sum(3), full.sum(1)
    else:
        k, d = factors(policy, u, v, option, delta, mask)
        post = independent + k * (d * obs).sum(2)[:, None] / z[:, None, None, None]
        raw = u.sum(1).unsqueeze(2) * v * obs / z[:, None, None, None]
    assert post.min() > -1e-10
    assert (post.sum(1) - raw.sum(2)).abs().max() < 1e-10
    post = post.clamp_min(0)
    now = post.sum((2, 3))
    old = u.sum((2, 3))
    info = torch.stack(
        (torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)),
        1,
    )
    reset = (fade * (info @ u.new_tensor(core[3:])).sigmoid())[:, None, None, None]
    if dense:
        tmp = (
            full * (1 - reset[..., None])
            + raw[:, None] * pi[..., None] * reset[..., None]
        )
        moved = arena.state.redistribute(tmp, u.new_full((len(u), 2), 0.1), True)
        kernel = torch.where(
            torch.eye(2, dtype=torch.bool), 1 - edge[..., None], edge[..., None]
        )
        nxt = torch.einsum("bcswi,bcsij->bcswj", moved, kernel)
        new_l, new_w = nxt.sum(3), nxt.sum(1)
    else:
        after = post * (1 - reset) + post.sum(1, keepdim=True) * pi * reset
        new_l = after * (1 - edge) + (after * edge).flip(-1)
        move = (u * edge).sum(1).unsqueeze(2) * v + (k * edge).sum(1).unsqueeze(2) * d
        turn = (1 - reset) * move * obs / z[:, None, None, None] + reset * (
            pi * edge
        ).sum(1).unsqueeze(2) * raw
        assert turn.min() > -1e-10 and (raw - turn).min() > -1e-10
        changed = raw - turn + turn.flip(-1)
        new_w = 0.9 * changed + 0.1 * arena.state.neighbor(changed)
    assert (new_l.sum(1) - new_w.sum(2)).abs().max() < 1e-10
    assert new_l.min() > -1e-10 and new_w.min() > -1e-10
    return (
        new_l.clamp_min(0),
        arena.norm(new_w.clamp_min(0), 2),
        z,
        arena.base.answers(raw, answer_mask, tab),
    )


def split_sources(data, t, ids, core, left, right):
    obs = data[3][ids, t]
    signs = data[1][ids, t + 2 : t + 5, 40].flip(-1)
    scale, lag, fade = left.new_tensor(core[:3]).sigmoid() * left.new_tensor(
        [0.8, 0.8, 0.5]
    )
    post, cond, z = arena.state.compact_step(left, right, obs)
    now = post.sum((2, 3))
    old = left.sum((2, 3))
    info = torch.stack(
        (torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)),
        1,
    )
    reset = (fade * (info @ left.new_tensor(core[3:])).sigmoid())[:, None, None, None]
    pi = left.new_tensor(arena.base.MASS)[None, :, None, None]
    after = post * (1 - reset) + post.sum(1, keepdim=True) * pi * reset
    edge = arena.base.switches(left, scale, lag, signs)[..., None]
    wire = 0.9 * cond + 0.1 * arena.state.neighbor(cond)
    # Two incoming products for each destination bit. Their sum has mass one per h.
    leaves = torch.stack((after * (1 - edge), (after * edge).flip(-1)), 1)
    channels = torch.stack((wire, wire.flip(-1)), 1)
    return leaves, channels


def execute(
    policy,
    data,
    core,
    init,
    calls,
    mode,
    dense=False,
    route="P",
    ledger=None,
    donors=None,
):
    mass, p = init
    when = torch.tensor([v[0] for v in calls])
    live = mass > 0
    p = p.flatten(0, 1)
    left = p.sum(2)[:, None] * p.new_tensor(arena.base.MASS)[None, :, None, None]
    right = arena.norm(p, 2)
    rows, tape, hashes = [], [], []
    chosen = torch.zeros_like(when)
    pending = peek = None
    feats = p.new_zeros((len(when), 12))
    for t in range(data[3].shape[1]):
        confirm = when == t
        idx, hyp = live.nonzero(as_tuple=True)
        rows.append(len(idx))
        basic = arena.state.compact_step(left, right, data[7][idx, t])[2]
        ahead, cond, z, answer = arena.step(data, t, idx, core, left, right, dense)
        if peek is not None:
            saved, raw = peek
            match = when[idx] == t - 2
            assert torch.equal(saved, idx[match])
            obs = data[3][saved, t]
            likelihood = raw * obs
            dist = likelihood / likelihood.flatten(1).sum(1)[:, None, None, None]
            answer[match] = arena.base.answers(
                dist, data[4][saved, t], data[5][saved, t]
            )
            peek = None
        if pending is not None:
            saved, delta, whole, mask = pending
            match = when[idx] == t - 1
            assert torch.equal(saved, idx[match])
            args = (
                policy,
                data,
                t,
                saved,
                core,
                left[match],
                right[match],
                chosen[saved],
                delta,
                whole,
                mask,
            )
            change = advance(*args, dense=dense or whole is not None)
            ll, rr, zz, yy = change
            assert (zz - z[match]).abs().max() < 1e-10 and (
                yy - answer[match]
            ).abs().max() < 1e-10
            if ledger is not None:
                big = advance(*args, dense=True)
                for small, ref in zip(change, big, strict=True):
                    assert (small - ref).abs().max() < 1.0e-10
                for j, i in enumerate(saved):
                    ledger[int(i)].extend(
                        [
                            data[3][i, t].tolist(),
                            data[1][i, t + 2 : t + 5, 40].flip(-1).tolist(),
                            ll[j].tolist(),
                            rr[j].tolist(),
                        ]
                    )
            if route == "O":
                peek = (saved, ll.sum(1).unsqueeze(2) * rr)
            else:
                ahead[match] = ll
                cond[match] = rr
            pending = None
        previous_l, previous_r = left, right
        left, right = ahead, cond
        assert z.min() > 0 and (z <= basic + EPS).all()
        w = torch.zeros_like(mass)
        w[idx, hyp] = mass[idx, hyp] * basic
        before = normalize(w)
        w[idx, hyp] = mass[idx, hyp] * z if dense else before[idx, hyp] * (z / basic)
        mass = normalize(w)
        panel = answer.new_zeros(len(mass), 6, 4)
        panel[idx, hyp] = answer
        out = (panel * mass[..., None]).sum(1)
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
            if route != "S":
                base_l, base_r = l, r
                mix_weights = a
                if route != "J":
                    ll, rr = split_sources(
                        data, t, idx[take], core, previous_l[take], previous_r[take]
                    )
                    assert (ll.sum(1) - left[take]).abs().max() < 1.0e-10
                    combined = (ll.sum(2).unsqueeze(3) * rr).sum(1)
                    assert (
                        combined - left[take].sum(1).unsqueeze(2) * right[take]
                    ).abs().max() < 1.0e-10
                    l = ll.unflatten(0, (-1, 6)).flatten(1, 2)
                    r = rr.unflatten(0, (-1, 6)).flatten(1, 2)
                    mix_weights = a.repeat_interleave(2, 1)
                    alpha = arena.norm(mix_weights[:, :, None, None] * l.sum(2), 1)
                mask = policy.partition(u, v, option, l, r, alpha)
                delta, strength, pos, neg = relation(
                    policy, option, u, v, l, r, alpha, mask
                )
                if donors is not None:
                    donors[ids] = strength
                if route in ("T", "X"):
                    alt = -strength if route == "T" else policy.bank[ids, option]
                    delta = alt * torch.where(alt >= 0, pos, neg)
                whole = None
                if route == "Q":
                    mixed = (
                        mix_weights[:, :, None, None, None, None]
                        * l.unsqueeze(4)
                        * r.unsqueeze(2)
                    ).sum(1)
                    whole = torch.where(
                        (option > 0)[:, None, None, None, None],
                        mixed,
                        u.unsqueeze(3) * v[:, None],
                    )
                if ledger is not None:
                    for j, i in enumerate(ids):
                        ledger[int(i)] = [
                            base_l[j].tolist(),
                            base_r[j].tolist(),
                            u[j].tolist(),
                            v[j].tolist(),
                            panel[i].tolist(),
                            delta[j].tolist(),
                            strength[j].tolist(),
                            mask[j].tolist(),
                            l[j, ::2].tolist(),
                            r[j, ::2].tolist(),
                        ]
                slot = take & (hyp == 0)
                left[slot], right[slot] = u, v
                pending = ids, delta, whole, mask
                mass[confirm] = 0.0
                mass[confirm, 0] = 1.0
        keep = mass[idx, hyp] > 0
        left, right = left[keep], right[keep]
        live = mass > 0
        assert len(left) == int(live.sum())
        tape.append((out, before, after, after))
        extras = [
            v
            for pair in (pending, peek)
            if pair is not None
            for v in pair
            if v is not None
        ]
        hashes.append(fingerprint(left, right, mass, live, out, chosen, *extras))
    return (
        tuple(torch.stack(series, 1) for series in zip(*tape, strict=True)),
        hashes,
        rows,
        feats,
    )


class Revision(Original):
    name = "incoming"

    def events(self, left, right, option):
        rows = option[:, None, None, None]
        classes = torch.arange(9)[None, :, None, None]
        A = torch.where(rows == 4, classes < 3, classes == (rows - 1).clamp_min(0))
        return A.expand_as(left).to(left.dtype), torch.zeros_like(right)

    def partition(self, u, v, option, l, r, alpha):
        A = self.events(u, v, option)[0]
        p = (arena.norm(u, 1) * A).sum(1)
        g = (arena.norm(l, 2) * A[:, None]).sum(2)
        score = ((alpha * (g - p[:, None])).unsqueeze(3) * r).sum(1)
        selected = (score > EPS) & (option > 0)[:, None, None, None]
        return (
            (selected * (1 << torch.arange(10))[None, None, :, None])
            .sum(2)
            .to(torch.int16)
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
        after = None
        rows = []
        for route in "PSQTO":
            if route == "S":
                merged = read(when, rows[0][:, 0], panel, joint, after)
                rows.append(merged[:, None].expand(-1, 5, -1, -1))
                continue
            save = route == "P" and not hasattr(self, "bank")
            donors = batch[0].new_zeros(len(mode), 2, 2) if save else None
            (p, b, a, _), _, _, x = execute(
                self, extended, core, batch, checks, mode, False, route, donors=donors
            )
            if save:
                self.bank = donors.unflatten(0, (-1, 5))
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
        for output in rows:
            for k in range(5):
                checked(rows[0][ix, 0, when + 1], output[ix, k, when + 1])
        ok = when < 18
        checked(rows[0][ix[ok], :, when[ok] + 2], rows[4][ix[ok], :, when[ok] + 2])
        for k in range(2, 5):
            checked(rows[2][:, 1], rows[2][:, k])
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
        "projected_support": execute(policy, data, core, init, calls, pick, route="J")[
            0
        ][0],
        "full_joint": table[:, 2, 1],
        "exchanged": execute(policy, data, core, init, calls, pick, route="X")[0][0],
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
        "projected_support",
        "exchanged",
        "full_joint",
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
        bank=policy.bank.tolist(),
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
