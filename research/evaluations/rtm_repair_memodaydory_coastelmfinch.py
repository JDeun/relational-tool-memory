"""Keep the most informative singleton cause and remaining causes."""

import json

import rtm_repair_memodaydory_citrusbaytern as arena
import torch
from rtm_repair_memodaydory_cedarcoastibis import features, fit_selector
from rtm_repair_memodaydory_hawthornbaykite import direct as six
from rtm_repair_memodaydory_hawthornbaykite import flip, normalize, read
from rtm_repair_memodaydory_hazelbayswift import split_sources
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

LENGTHS = (0, 1, 2, 4, 20)
SEEDS = range(404301001, 404301009)


def project(table):
    return table.sum(3), arena.norm(table.sum(1), 2)


def outer(left, right):
    return left.unsqueeze(3) * right[:, None]


def divide(a, b):
    return torch.where(b > 0, a / b.clamp_min(1e-100), 0.0)


def invert(p):
    left, right = project(p)
    base = outer(left, right)
    excess = p - base
    allowed = torch.where(excess > 0, base / excess.clamp_min(1e-100), 1.0)
    amount = allowed.amin((1, 3), keepdim=True).clamp(0, 1)
    out = (base - amount * excess).clamp_min(0)
    assert (out.sum(1) - p.sum(1)).abs().max() < 1e-10
    assert (out.sum(3) - p.sum(3)).abs().max() < 1e-10
    return out


def compress(U, V, X, Y):
    left = U + V
    right = arena.norm(X + Y, 2)
    x = U.sum(1, keepdim=True)
    y = V.sum(1, keepdim=True)
    assert (x.squeeze(1) - X.sum(2)).abs().max() < 1e-10
    assert (y.squeeze(1) - Y.sum(2)).abs().max() < 1e-10
    k = U - divide(x, x + y) * left
    d = arena.norm(X, 2) - arena.norm(Y, 2)
    valid = (x * y) > 0
    k = torch.where(valid, k, 0.0)
    d = torch.where(valid.transpose(1, 2), d, 0.0)
    return left, right, k, d


def move(w):
    return 0.9 * w + 0.1 * arena.state.neighbor(w)


def advance(policy, data, t, ids, core, u, v, k=None, d=None, whole=None, exact=False):
    obs = data[3][ids, t]
    signs = data[1][ids, t + 2 : t + 5, 40].flip(-1)
    scale, lag, fade = u.new_tensor(core[:3]).sigmoid() * u.new_tensor([0.8, 0.8, 0.5])
    pi = u.new_tensor(arena.base.MASS)[None, :, None, None]
    edge = arena.base.switches(u, scale, lag, signs)[..., None].expand(-1, -1, -1, 2)
    independent, _, z = arena.state.compact_step(u, v, obs)
    assert z.min() > 0
    full = None
    if whole is not None:
        assert whole.min() > -1e-10 and (whole.sum(3) - u).abs().max() < 1e-10
        assert (whole.sum(1) - u.sum(1).unsqueeze(2) * v).abs().max() < 1e-10
        unscaled = whole * obs[:, None]
        assert (unscaled.flatten(1).sum(1) - z).abs().max() < 1e-10
        full = unscaled / z[:, None, None, None, None]
        post, raw = full.sum(3), full.sum(1)
    else:
        post = independent + k * (d * obs).sum(2)[:, None] / z[:, None, None, None]
        raw = u.sum(1).unsqueeze(2) * v * obs / z[:, None, None, None]
    assert post.min() > -1.0e-10 and (post.sum(1) - raw.sum(2)).abs().max() < 1e-10
    now = post.sum((2, 3))
    old = u.sum((2, 3))
    info = torch.stack(
        (torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)),
        1,
    )
    reset = (fade * (info @ u.new_tensor(core[3:])).sigmoid())[:, None, None, None]
    after = post * (1 - reset) + post.sum(1, keepdim=True) * pi * reset
    assert after.min() > -1e-10
    if full is not None:
        tmp = (
            full * (1 - reset[..., None])
            + raw[:, None] * pi[..., None] * reset[..., None]
        )
        moved = arena.state.redistribute(tmp, u.new_full((len(u), 2), 0.1), True)
        stay = moved * (1 - edge.unsqueeze(3))
        switch = (moved * edge.unsqueeze(3)).flip(-1)
        joint = stay + switch
        if exact:
            left, right = project(joint)
            return left, right, None, None, joint
        U, V, X, Y, reduced = policy.project_full(joint, stay, switch)
    else:
        U, V, X, Y = policy.project_small(
            u, v, k, d, raw, edge, after, obs, z, reset, pi
        )
        reduced = None
    assert min(m.min() for m in (U, V, X, Y)) > -1e-10
    left, right, nk, nd = compress(*[m.clamp_min(0) for m in (U, V, X, Y)])
    if reduced is not None:
        assert (reduced - outer(left, right) - outer(nk, nd)).abs().max() < 1e-10
    return left, right, nk, nd, reduced


def execute(policy, data, core, init, calls, mode, dense=False, route="P", ledger=None):
    mass, p = init
    when = torch.tensor([v[0] for v in calls])
    live = mass > 0
    p = p.flatten(0, 1)
    left = p.sum(2)[:, None] * p.new_tensor(arena.base.MASS)[None, :, None, None]
    right = arena.norm(p, 2)
    rows, tape, hashes = [], [], []
    chosen = torch.zeros_like(when)
    initial = past = peek = None
    feats = p.new_zeros((len(when), 12))
    for t in range(data[3].shape[1]):
        confirm = when == t
        idx, hyp = live.nonzero(as_tuple=True)
        rows.append(len(idx))
        basic = arena.state.compact_step(left, right, data[7][idx, t])[2]
        ahead, cond, z, answer = arena.step(data, t, idx, core, left, right, dense)
        elapsed = t - when[idx]
        lengths = when.new_tensor(LENGTHS)[chosen]
        active = (elapsed > 0) & (elapsed <= lengths[idx])
        if peek is not None:
            saved, raw = peek
            match = (elapsed >= 2) & (elapsed <= lengths[idx] + 1) & (lengths[idx] > 0)
            assert torch.equal(saved, idx[match])
            obs = data[3][saved, t]
            w = raw * obs
            dist = w / w.flatten(1).sum(1)[:, None, None, None]
            answer[match] = arena.base.answers(
                dist, data[4][saved, t], data[5][saved, t]
            )
            peek = None
        if active.any():
            where = active.nonzero().flatten()
            ids = idx[where]
            age = elapsed[where]
            assert (hyp[where] == 0).all()
            exact = route in ("Q", "T", "O")
            large = exact or dense
            nxt = left.new_empty((len(ids), 9, 2, 10, 2)) if large else None
            ks, ds = None, None
            if not large:
                ks, ds = torch.empty_like(left[where]), torch.empty_like(right[where])
            partial = []
            for group, held in ((age == 1, initial), (age > 1, past)):
                if not group.any():
                    assert held is None
                    continue
                saved, k, d, whole = held
                part = where[group]
                assert torch.equal(saved, ids[group])
                args = policy, data, t, saved, core, left[part], right[part]
                ll, rr, nk, nd, table = advance(*args, k, d, whole, exact)
                if ledger is not None:
                    base = (
                        whole
                        if whole is not None
                        else outer(left[part], right[part]) + outer(k, d)
                    )
                    ref = advance(*args, whole=base)
                    for small, big in zip((ll, rr, nk, nd), ref[:4], strict=True):
                        assert (small - big).abs().max() < 1e-10
                    for j, i in enumerate(saved):
                        ledger[int(i)][-1].append(
                            [
                                data[3][i, t].tolist(),
                                data[1][i, t + 2 : t + 5, 40].flip(-1).tolist(),
                                ll[j].tolist(),
                                rr[j].tolist(),
                            ]
                        )
                if route == "O":
                    partial.append((group, ll.sum(1).unsqueeze(2) * rr))
                else:
                    ahead[part], cond[part] = ll, rr
                if large:
                    nxt[group] = table
                else:
                    ks[group], ds[group] = nk, nd
            hold = age < lengths[ids]
            if route == "O":
                raw = torch.empty_like(right[where])
                for group, w in partial:
                    raw[group] = w
                peek = (ids, raw)
                if hold.any():
                    sl, sr = split_sources(
                        data, t, ids[hold], core, left[where[hold]], right[where[hold]]
                    )
                    nxt[hold] = (sl.unsqueeze(4) * sr.unsqueeze(2)).sum(1)
            past = None
            if hold.any():
                if large:
                    full = nxt[hold]
                    past = (
                        ids[hold],
                        None,
                        None,
                        invert(full) if route == "T" else full,
                    )
                else:
                    past = ids[hold], ks[hold], ds[hold], None
        else:
            assert initial is None and past is None
        initial = None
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
                ll, rr = split_sources(
                    data, t, idx[take], core, previous_l[take], previous_r[take]
                )
                assert (ll.sum(1) - left[take]).abs().max() < 1.0e-10
                combined = (ll.sum(2).unsqueeze(3) * rr).sum(1)
                assert (
                    combined - left[take].sum(1).unsqueeze(2) * right[take]
                ).abs().max() < 1.0e-10
                leaves = ll.unflatten(0, (-1, 6))
                channels = rr.unflatten(0, (-1, 6))
                use = option != 0
                if use.any():
                    whole = (
                        a[use, :, None, None, None, None, None]
                        * leaves[use].unsqueeze(5)
                        * channels[use].unsqueeze(3)
                    ).sum((1, 2))
                    if route == "T":
                        whole = invert(whole)
                    initial = ids[use], None, None, whole
                if ledger is not None:
                    for j, i in enumerate(ids):
                        ledger[int(i)] = [
                            l[j].tolist(),
                            r[j].tolist(),
                            u[j].tolist(),
                            v[j].tolist(),
                            panel[i].tolist(),
                            leaves[j, :, 0].tolist(),
                            channels[j, :, 0].tolist(),
                            [],
                        ]
                slot = take & (hyp == 0)
                left[slot], right[slot] = u, v
                mass[confirm] = 0.0
                mass[confirm, 0] = 1.0
        keep = mass[idx, hyp] > 0
        left, right = left[keep], right[keep]
        live = mass > 0
        assert len(left) == int(live.sum())
        tape.append((out, before, after, after))
        extras = [
            v
            for pair in (initial, past, peek)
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
    name = "cause"

    @staticmethod
    def select(left, total, get):
        mass = left.sum(1)
        norm = arena.norm(total, 2)
        best = torch.full_like(mass, -1.0)
        chosen = torch.zeros_like(mass, dtype=torch.long)
        first = torch.zeros_like(total)
        for c in range(9):
            row = get(c)
            x = left[:, c]
            assert (x - row.sum(2)).abs().max() < 1e-10
            diff = row - x.unsqueeze(2) * norm
            score = divide(mass * diff.square().sum(2), x * (mass - x))
            better = score > best + 1e-12
            best = torch.where(better, score, best)
            chosen = torch.where(better, c, chosen)
            first = torch.where(better.unsqueeze(2), row, first)
        mask = torch.arange(9)[None, :, None, None] == chosen.unsqueeze(1)
        return left * mask, left * (~mask), first, total - first

    def project_full(self, joint, stay, switch):
        U, V, X, Y = self.select(joint.sum(3), joint.sum(1), lambda c: joint[:, c])
        reduced = outer(U, arena.norm(X.clamp_min(0), 2)) + outer(
            V, arena.norm(Y.clamp_min(0), 2)
        )
        return U, V, X, Y, reduced

    def project_small(self, u, v, k, d, raw, edge, after, obs, z, reset, pi):
        weight = (u * edge).sum(1).unsqueeze(2) * v + (k * edge).sum(1).unsqueeze(2) * d
        change = (1 - reset) * weight * obs / z[:, None, None, None] + reset * (
            pi * edge
        ).sum(1).unsqueeze(2) * raw
        total = move(raw - change) + move(change).flip(-1)
        left = after * (1 - edge) + (after * edge).flip(-1)

        def row(c):
            base = u[:, c].unsqueeze(2) * v + k[:, c].unsqueeze(2) * d
            moved = move(
                (1 - reset) * base * obs / z[:, None, None, None]
                + reset * pi[:, c].unsqueeze(2) * raw
            )
            prob = edge[:, c].unsqueeze(2)
            return moved * (1 - prob) + (moved * prob).flip(-1)

        return self.select(left, total, row)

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
            (p, b, a, _), _, _, x = execute(
                self, extended, core, batch, checks, mode, False, route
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
        for output in rows:
            for k in range(5):
                checked(rows[0][ix, 0, when + 1], output[ix, k, when + 1])
        ok = when < 18
        checked(rows[0][ix[ok], :, when[ok] + 2], rows[4][ix[ok], :, when[ok] + 2])
        checked(rows[0][ix[ok], :, when[ok] + 2], rows[2][ix[ok], :, when[ok] + 2])
        for side in (0, 2, 3, 4):
            for k, duration in enumerate(LENGTHS[:-1]):
                equal = torch.arange(20)[None, :] <= when[:, None] + duration + 1
                checked(rows[side][:, k][equal], rows[side][:, 4][equal])
        checked(rows[0][:, 1], rows[2][:, 1])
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
        "once": table[:, 0, 1],
        "rolling": table[:, 0, 4],
        "full_joint": table[:, 2, 4],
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
        "once",
        "rolling",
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
