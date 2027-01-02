"""Route wire probability inside the transition after one real verification."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_ivybluffwren as ivy
import rtm_repair_memodaydory_mistcedarwren as prior_work
import rtm_repair_memodaydory_oceanwillowtern as ocean
import rtm_repair_memodaydory_ridgeashkite as ridge
import torch
from rtm_repair_memodaydory_hawthornbaykite import fingerprint, flip, normalize
from rtm_repair_memodaydory_hazelbayswift import split_sources
from rtm_repair_memodaydory_laurelbanktern import project_mixture
from rtm_repair_memodaydory_sandbirchauk import (
    EPS,
    Answer,
    Conditional,
    Projection,
    Reader,
    Shared,
    a,
    advance,
    agree,
    archive,
    arena,
    assess,
    blocks,
    counts,
    examples,
    first_best,
    forward,
    incoming,
    init_live,
    join,
    learned,
    mix,
    old,
    opportunity_features,
    prefer,
    prior,
    proposal,
    rank,
    short_path,
    stack,
    targets,
    train,
    training,
    update,
    visible,
)

SEEDS = range(416101001, 416101009)


def acquire(first, n, coef, core, rule):
    arms = ("memory",)
    online_key = "memory"
    question = Answer()
    bank = []
    initial = []
    records = []
    for i, k in product(range(n), range(8)):
        seed = first + i
        flips = a.model.damage(seed, k, a.model.variant(first, k, i))
        events = a.release(
            seed,
            k,
            a.q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            a.x.truth(seed, k),
            seed,
            a.schedule(seed, k),
        )
        ar, logs = a.transfer(events, k % 2, flips)
        p = a.initial(ar, coef)
        initial.append(p)
        records.append((ar, tuple(map(bool, flips)), []))
        bank.append((events, k % 2, logs))
    parts = archive(records, coef)
    live = init_live([v[0] for v in records], coef)
    reader = Reader([v[0] for v in records], coef)
    choices = {k: [None] * len(records) for k in arms}
    m = len(records)
    base = [[] for _ in bank]
    replacements = {key: {} for key in arms}
    decisions = {key: {} for key in arms}
    signals = [[] for _ in bank]
    paths = [[] for _ in bank]
    l, r, alpha = incoming(parts)

    evidence = []
    masks = []
    maps = []
    signs = stack(
        [np.array([2 * int(v[2]) - 1 for v in ar], dtype=float) for ar, _, _ in records]
    )
    moments = [a.moments(p) for p in initial]
    p0 = stack(initial)
    for t in range(20):
        batch = {}
        for i, (events, flag, _) in enumerate(bank):
            event = next(events)
            board, scout, service, _, masked = event
            pre = a.prepare(event, a.x.law(flag))
            assert len(service.calls["same"]) == 1 and not service.verify.used
            row, known = a.q.tools.observe(event, pre, 2)
            mask = a.q.bits(event)[2]
            assert len(service.calls["same"]) == 2 and service.calls["same"][1][0] == 2
            pack = a.q.v.packet(row, known, pre[2])
            base[i].append((row, mask, pack))
            _, moments[i], _, mass = a.transition(moments[i], row, mask, pack)
            records[i][2].append(float(mass))
            if 2 <= t <= 16 and (any(i not in decisions[k] for k in arms)):
                bit = row[7][1]
                batch[i] = a.panels(
                    board, scout, masked, *pre[:2], 2, bit, pre[2][:, 2, bit], pre[4]
                )
        obs = stack([s[-1][0][3] for s in base])
        mask = stack([s[-1][1] for s in base]).bool()
        evidence.append(
            torch.stack([obs, torch.where(mask[..., None], obs.flip(-1), obs)], 1)
        )
        masks.append(mask)
        maps.append(stack([s[-1][2][2] for s in base]))
        signs = torch.cat(
            [signs, signs.new_tensor([[2 * int(s[-1][0][6]) - 1] for s in base])], 1
        )
        signal = torch.zeros(m, signs.shape[1], 41, dtype=signs.dtype)
        signal[..., 40] = signs
        partial = [
            p0,
            signal,
            None,
            torch.stack(evidence, 1),
            torch.stack(masks, 1),
            torch.stack(maps, 1),
            None,
            torch.stack(evidence, 1),
            None,
        ]
        todo = list(batch) if t >= 2 else list(range(m))
        live_ids = [i for i in range(m) if i not in decisions[online_key]]
        here = reader.begin(partial, t, live_ids)
        where = {i: j for j, i in enumerate(live_ids)}
        if not todo:
            reader.finish(partial, t, core, replacements[online_key])
            continue
        raw6, q6, z6 = advance(live, partial, core, t, todo)
        previous, x = update(l, r, alpha, parts, partial, core, t, todo)
        if t < 2:
            reader.finish(partial, t, core, replacements[online_key])
            continue
        locked = []
        for j, i in enumerate(todo):
            cells, menus = batch[i]
            row, mask0, pack = base[i][-1]
            public = x[j].numpy()
            scores = assess(
                previous[j], float(public[9]), mask0, (row[3], pack[2]), menus, public
            )
            score2 = [float(v[0]) for v in scores]
            standard = int(first_best(score2))
            _, option = proposal(question, raw6[j], q6[j], z6[j], mask0, row[3], menus)
            if i in where:
                # Cross-check the live reader against a six-state, basic-only tape.
                _, online = proposal(
                    question, *(v[where[i]] for v in here), mask0, row[3], menus
                )
                assert np.max(abs(np.array(online[0]) - option[0])) < 1.0e-10
                assert (
                    max(
                        abs(u[0] - v[0])
                        for u, v in zip(online[1], option[1], strict=True)
                    )
                    < 1.0e-10
                )
                option = online
            score6 = [r[0] for r in option[1]]
            best6 = int(prefer(score6, standard))
            signals[i].append(opportunity_features(option))
            threshold = rule.threshold(t, signals[i])
            paths[i].append([t, max(score2), score2, score6, threshold])
            chosen = (
                {"memory": best6} if t == 16 or max(score6) >= threshold - EPS else {}
            )
            for key in chosen:
                choices[key][i] = option
            locked.append((i, chosen, scores))
        for i, chosen, scores in locked:
            cells, menus = batch[i]
            row, mask0, pack = base[i][-1]
            check = row[1].verify
            assert not check.used
            seen = {}
            for key, action in chosen.items():
                assert action in (0, 1, 2) and i not in decisions[key]
                bit = int(check.ask(key, cells[action]))
                assert bit == seen.setdefault(action, bit)
                ev, tab = menus[action][bit]
                assert np.min(ev) >= 0
                prob = scores[action][2][bit]
                assert prob > 0
                reply = ((*row[:3], ev, *row[4:]), mask0, (ev, pack[1], tab))
                replacements[key][i] = (t, reply)
                decisions[key][i] = [
                    t,
                    int(action),
                    bit,
                    float(prob),
                    float(scores[action][3][bit]),
                    (scores[action][4][bit] / prob).tolist(),
                    [[item[0], item[1]] for item in scores],
                ]
            assert check.used == set(chosen)
        reader.finish(partial, t, core, replacements[online_key])
    assert all(len(d) == m for d in decisions.values())
    combined = {}
    sealed = []
    for key in (*arms, "skip"):
        rows = []
        for i, seq in enumerate(base):
            ar = records[i][0]
            s = list(seq)
            if key != "skip":
                t, reply = replacements[key][i]
                assert [j for j, o in enumerate(seq) if key in o[0][1].verify.used] == [
                    t
                ]
                s[t] = reply
            frozen = visible(initial[i], ar, s)
            rows.append((*frozen[:7], partial[3][i : i + 1], None))
            if key == "memory":
                sealed.append((bank[i][2], s))
        combined[key] = join(rows)
    for u, v in zip(combined["skip"], partial, strict=True):
        if u is not None:
            assert torch.equal(u, v)
    calls = {k: [decisions[k][i] for i in range(m)] for k in arms}
    assert all(all(v is not None for v in c) for c in choices.values())
    return (
        combined["memory"],
        combined["skip"],
        sealed,
        records,
        calls["memory"],
        signals,
        paths,
        choices["memory"],
        reader,
    )


def divide(a, b):
    return torch.where(b > 0, a / b.clamp_min(1e-100), 0.0)


def close(x, y):
    assert x.shape == y.shape
    gap = float((x - y).abs().max())
    assert gap < 1.0e-10, gap
    return gap


COMPONENT = [0, 0, 0, 1, 2, 2, 3, 2, 3, 3]
N0 = [1, 0, 2, 3, 4, 7, 8, 5, 6, 9]
N1 = [2, 1, 0, 3, 7, 5, 9, 4, 8, 6]


def compose(m, amount, local=False):
    n = len(m)
    e = (
        m.new_full((n, 1), amount)
        if not torch.is_tensor(amount)
        else amount.reshape(n, 1)
    )
    return torch.cat((m, e, m.new_full((n, 1), float(local))), 1)


class Policy:
    name = "bridge"
    amount = 0.025

    def trust(self, before, after, modes):
        m = (after[:, :, None] * modes).sum(1)
        close(m.sum(1), m.new_ones(len(m)))
        return compose(m, self.amount)

    def preference(self, r):
        return r


def route(v, r):
    # Compact conditional states, batch by state by wire by bit.
    target = r[:, :10]
    eps = r[:, 10].view(-1, 1, 1, 1)
    within = r[:, 11].bool().view(-1, 1, 1, 1)
    assert float(eps.min()) >= 0 and float(eps.max()) <= 0.1
    central = 0.9 * v + (0.1 - eps) * 0.5 * (v[:, :, N0, :] + v[:, :, N1, :])
    pulled = v.sum(2, keepdim=True) * target[:, None, :, None]
    if within.any():
        restricted = torch.empty_like(v)
        for j in range(4):
            group = [k for k, g in enumerate(COMPONENT) if g == j]
            weights = target[:, group]
            z = weights.sum(1, keepdim=True)
            initial = v[:, :, group, :]
            proposal = (
                initial.sum(2, keepdim=True) * divide(weights, z)[:, None, :, None]
            )
            restricted[:, :, group, :] = torch.where(
                z[:, None, :, None] > 0, proposal, initial
            )
        pulled = torch.where(within, restricted, pulled)
    out = central + eps * pulled
    close(out.sum(2), v.sum(2))
    return out


def matrix(v, r):
    # Dense table acts on the source index. Probabilities for equal destinations add.
    eye = torch.eye(10, dtype=v.dtype, device=v.device)
    idx = torch.tensor(COMPONENT, device=v.device)
    allowed = (idx[:, None] == idx[None, :])[None] | (r[:, 11, None, None] == 0)
    target = r[:, None, :10] * allowed
    den = target.sum(-1, keepdim=True)
    transition = torch.where(den > 0, divide(target, den), eye)
    eps = r[:, 10, None, None]
    kernel = 0.9 * eye + (0.1 - eps) * 0.5 * (eye[N0] + eye[N1]) + eps * transition
    assert kernel.min() >= 0
    close(kernel.sum(-1), torch.ones_like(r[:, :10]))
    return torch.einsum("ncswi,nwj->ncsji", v, kernel)


def distribution(l, v):
    m = (l.sum(2).unsqueeze(3) * v).sum((2, 4))
    assert m.shape == (len(l), 6, 10)
    close(m.sum(2), m.new_ones(len(l), 6))
    return m


def opening(data, core, init, when):
    # Six separate filters until and including the actual response.
    mass, p = init
    n = len(mass)
    left = (
        p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    )
    right = arena.norm(p, 3)
    start = mass.clone()
    before = torch.empty_like(start)
    after = torch.empty_like(start)
    dest_l = torch.empty_like(left)
    dest_r = torch.empty_like(right)
    whole = p.new_zeros((n, 9, 2, 10, 2))
    mixed = whole.clone()
    trace = p.new_zeros(n, 20, 4)
    for t in range(int(when.max()) + 1):
        ids = (when >= t).nonzero().flatten()
        idx = ids.repeat_interleave(6)
        l, r = left[ids].flatten(0, 1), right[ids].flatten(0, 1)
        extra = arena.state.compact_step(l, r, data[7][idx, t])[2]
        u, v, z, ans = arena.step(data, t, idx, core, l, r, False)
        b = normalize(start[ids] * extra.view(-1, 6))
        a1 = normalize(start[ids] * z.view(-1, 6))
        trace[ids, t] = (ans.view(-1, 6, 4) * a1[:, :, None]).sum(1)
        left[ids] = u.unflatten(0, (-1, 6))
        right[ids] = v.unflatten(0, (-1, 6))
        start[ids] = a1
        final = when[ids] == t
        if final.any():
            done = ids[final]
            hit = final.repeat_interleave(6)
            before[done], after[done] = b[final], a1[final]
            dest_l[done], dest_r[done] = left[done], right[done]
            ll, rr = split_sources(data, t, idx[hit], core, l[hit], r[hit])
            close(ll.sum(1), u[hit])
            pair = (ll.unsqueeze(4) * rr.unsqueeze(2)).sum(1)
            post = pair.unflatten(0, (-1, 6))
            co = after[done, :, None, None, None, None]
            whole[done] = (co * post).sum(1)
            mixed[done] = (co * left[done].unsqueeze(4) * right[done].unsqueeze(2)).sum(
                1
            )
    u, v = project_mixture(after, dest_l, dest_r)
    for joint in (mixed, whole):
        close(joint.sum(3), u)
        close(joint.sum(1), u.sum(1).unsqueeze(2) * v)
    return trace, before, after, dest_l, dest_r, u, v, mixed, whole


def reset(post, rho):
    rate = rho.view(-1, *([1] * (post.ndim - 1)))
    pi = post.new_tensor(arena.base.MASS).view(1, 9, *([1] * (post.ndim - 2)))
    return (1 - rate) * post + rate * post.sum(1, keepdim=True) * pi


def transition(policy, core, s, mask, table, obs, r, l=None, v=None, joint=None):
    dense = joint is not None
    if dense:
        l = joint.sum(3)
        mass = joint * obs[:, None]
        z = mass.flatten(1).sum(1)
        post = mass / z[:, None, None, None, None]
        raw = post.sum(1)
        now = post.sum((2, 3, 4))
    else:
        post, v, z = arena.state.compact_step(l, v, obs)
        raw = post.sum(1).unsqueeze(2) * v
        now = post.sum((2, 3))
    assert z.min() > 0
    ans = arena.base.answers(raw, mask, table)
    old = l.sum((2, 3))
    features = torch.stack(
        [torch.ones_like(z), 2 * z - 1, now.square().sum(1), (now - old).abs().sum(1)],
        1,
    )
    scale, lag, fade = l.new_tensor(core[:3]).sigmoid() * l.new_tensor([0.8, 0.8, 0.5])
    rho = fade * (features @ l.new_tensor(core[3:])).sigmoid()
    assert rho.min() >= 0 and rho.max() <= 0.5
    after = reset(post, rho)
    d = policy.preference(r)
    f = arena.base.switches(l, scale, lag, s)
    if dense:
        moved = matrix(after, d)
        edge = f[..., None, None]
        nxt = moved * (1 - edge) + (moved * edge).flip(-1)
        return ans, z, rho, nxt
    edge = f[..., None].expand(-1, -1, -1, 2)
    u, w = arena.state.transport(after, route(v, d), edge)
    return ans, z, rho, u, w


def tick(data, ids, t):
    return (
        data[1][ids, t + 2 : t + 5, 40].flip(-1),
        data[4][ids, t],
        data[5][ids, t],
        data[3][ids, t],
    )


def propagated(
    policy, core, data, when, prefix, u, v, r, kind="carry", size=20, witness=False
):
    left, right = u.clone(), v.clone()
    prob = prefix[:, :size].clone()
    sig = []
    log = [[] for _ in range(len(when))]
    for t in range(size):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            sig.append(None)
            continue
        pre = tick(data, ids, t)
        signal = (
            r[ids]
            if kind != "once"
            else torch.where((t == when[ids] + 1)[:, None], r[ids], 0.0)
        )
        ans, _, rho, l, w = transition(
            policy, core, *pre, signal, left[ids], right[ids]
        )
        prob[ids, t] = ans
        left[ids], right[ids] = l, w
        sig.append(fingerprint(ids, l, w, signal, ans))
        if witness:
            for j, i in enumerate(ids):
                log[int(i)].append([float(rho[j]), l[j].tolist(), w[j].tolist()])
    return prob, sig, log


def transient(policy, core, data, when, prefix, u, v, r):
    left, right = u.clone(), v.clone()
    prob = prefix.clone()
    for t in range(20):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        pre = tick(data, ids, t)
        ans, _, _, l, w = transition(policy, core, *pre, r[ids], left[ids], right[ids])
        if t < 19:
            _, mask, tab, obs = tick(data, ids, t + 1)
            out = l.sum(1).unsqueeze(2) * w * obs
            prob[ids, t + 1] = arena.base.answers(
                out / out.flatten(1).sum(1)[:, None, None, None], mask, tab
            )
        fresh = ids[when[ids] == t - 1]
        prob[fresh, t] = ans[when[ids] == t - 1]
        left[ids], right[ids] = arena.step(
            data, t, ids, core, left[ids], right[ids], False
        )[:2]
    return prob


def dense_path(policy, core, data, when, prefix, joint, r, project=False, single=False):
    joint = joint.clone()
    estimate = prefix.clone()
    if single:
        joint = (
            data[0][:, None]
            * joint.new_tensor(arena.base.MASS)[None, :, None, None, None]
        )
    for t in range(20):
        ids = torch.arange(len(r)) if single else (when < t).nonzero().flatten()
        if not len(ids):
            continue
        trust = torch.where((when[ids] < t)[:, None], r[ids], 0.0)
        value, _, _, nxt = transition(
            policy, core, *tick(data, ids, t), trust, joint=joint[ids]
        )
        estimate[ids, t] = value
        if project:
            nxt = nxt.sum(3).unsqueeze(3) * arena.norm(nxt.sum(1), 2)[:, None]
        joint[ids] = nxt
    return estimate


def separated(policy, core, data, when, prefix, left, right, mass, r):
    u, v, weights = left.clone(), right.clone(), mass.clone()
    output = prefix.clone()
    for t in range(20):
        ids = (when < t).nonzero().flatten()
        if not len(ids):
            continue
        idx = ids.repeat_interleave(6)
        val, z, _, l, w = transition(
            policy,
            core,
            *tick(data, idx, t),
            r[idx],
            u[ids].flatten(0, 1),
            v[ids].flatten(0, 1),
        )
        u[ids], v[ids] = l.unflatten(0, (-1, 6)), w.unflatten(0, (-1, 6))
        weights[ids] = normalize(weights[ids] * z.view(-1, 6))
        output[ids, t] = (weights[ids, :, None] * val.view(-1, 6, 4)).sum(1)
    return output


def revise(policy, data, core, public, calls, coef, pred, errors):
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))

    def build(history, diagnose=False):
        start = prior(history, coef)
        bundle = opening(data, core, start, when)
        prefix, b, q, l, v, u, w, _mixed, _whole = bundle
        modes = distribution(l, v)
        r = policy.trust(b, q, modes)
        assert r.shape == (len(calls), 12) and r.min() >= 0 and r.max() <= 1.0 + 1e-10
        path, hashes, tape = propagated(
            policy, core, data, when, prefix, u, w, r, witness=diagnose
        )
        return path, hashes, r, tape, bundle, start

    path, h, r, tape, bundle, start = build(public, True)
    prefix, b, q, l, v, u, w, mixed, whole = bundle
    zero = torch.zeros_like(r)
    conditioned = policy.trust(b, b, distribution(l, v))

    def small(trust, kind="carry"):
        return propagated(policy, core, data, when, prefix, u, w, trust, kind)[0]

    def full(table, trust, **kw):
        return dense_path(policy, core, data, when, prefix, table, trust, **kw)

    def check(x, y):
        errors.append(close(x, y))

    prod = u.unsqueeze(3) * w.unsqueeze(1)
    modes = distribution(l, v)
    a = q[:, :1]
    clean = modes[:, 0]
    tail = q[:, 1:].sum(1, keepdim=True)
    damage = torch.where(
        tail > 0,
        divide((q[:, 1:, None] * modes[:, 1:]).sum(1), tail),
        modes[:, 1:].mean(1),
    )
    rev = compose((1 - a) * clean + a * damage, r[:, 10])
    swap = compose(r[:, :10].flip(1), r[:, 10])
    local = compose(r[:, :10], r[:, 10], True)
    pred.update(
        local=small(local),
        clean_gate=small(compose(clean, r[:, 10])),
        damage_gate=small(compose(damage, r[:, 10])),
    )
    check(pred["local"], full(prod, local, project=True))
    for name, earlier in (
        ("weak", ivy.Policy()),
        ("fast", ocean.Policy()),
        ("sharp", ridge.Policy()),
    ):
        oldscore = earlier.trust(b, q, modes)
        tape0 = ivy.schedule(earlier, core, data, when, u, w, oldscore)[0]
        pred[name] = ivy.propagated(earlier, core, data, when, prefix, u, w, tape0)[0]
    pred.update(
        updated=path,
        neutral=small(zero),
        reverse_trust=small(rev),
        swap_trust=small(swap),
        pre_trust=small(conditioned),
        once=small(r, "once"),
        output_gate=transient(policy, core, data, when, prefix, u, w, r),
        updated_external=full(prod, r, project=True),
        full_gate=full(whole, r),
        full_neutral=full(whole, zero),
        mixture_gate=full(mixed, r),
        mixture_neutral=full(mixed, zero),
        from_product=full(prod, r),
        product_neutral=full(prod, zero),
        single_gate=full(prod, r, single=True),
        single_neutral=full(prod, zero, single=True),
        split_gate=separated(policy, core, data, when, prefix, l, v, q, r),
    )
    check(pred["memory"], pred["neutral"])
    check(pred["adjust"], pred["single_neutral"])
    check(pred["disabled"], separated(policy, core, data, when, prefix, l, v, q, zero))
    check(path, pred["updated_external"])
    check(pred["neutral"], small(compose(clean, 0.0)))
    check(pred["neutral"], full(prod, zero, project=True))
    check(path[index, when + 1], pred["neutral"][index, when + 1])
    check(path[index, when + 2], pred["output_gate"][index, when + 2])
    for name in ("once", "from_product"):
        check(path[index, when + 2], pred[name][index, when + 2])
    for role, name in (("P", "moment"), ("Q", "previous_full")):
        pred[name] = prior_work.execute(
            prior_work.Revision(), data, core, start, calls, 4, route=role
        )[0][0]
    check(pred["previous_full"], pred["full_neutral"])
    # Truncation never opens a later row. The prefix before confirmation is
    # separately checked against the live reader in study.
    for size in range(1, 21):
        cut = arena.cut(data, index, size)
        val, sig, _ = propagated(policy, core, cut, when, prefix, u, w, r, size=size)
        assert sig == h[:size] and torch.equal(val, path[:, :size])
    log = {
        "before": b.tolist(),
        "after": q.tolist(),
        "r": r.tolist(),
        "pre": conditioned.tolist(),
        "init": start[1].tolist(),
        "wiring": distribution(l, v).tolist(),
        "ledger": tape,
        "hashes": h,
        "obs": data[3].tolist(),
        "base": data[7].tolist(),
        "signs": data[1][:, :, 40].tolist(),
        "mask": data[4].int().tolist(),
        "tables": data[5].tolist(),
        "p0": data[0].tolist(),
    }

    def restore(records):
        clean = [flip(item[0], item[1]) for item in records]
        corrected, states, trust, _, new, _ = build(clean)
        original, _before, after, _, _, left, right, _, _ = new
        check(
            corrected,
            dense_path(
                policy,
                core,
                data,
                when,
                original,
                left.unsqueeze(3) * right.unsqueeze(1),
                trust,
                project=True,
            ),
        )
        for records0, out, sig, expected in (
            (public, path, h, r),
            (clean, corrected, states, trust),
        ):
            repeated, hashes, score, _, _, _ = build(records0)
            assert (
                sig == hashes
                and torch.equal(repeated, out)
                and torch.equal(score, expected)
            )
        log.update(
            corrected=states, repair_trust=trust.tolist(), repair_q=after.tolist()
        )
        return corrected

    return log, restore


@torch.no_grad()
def study(seeds, method=None):
    policy = method or Policy()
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
    data, skip, sealed, records, calls, signals, paths, options, reader = acquire(
        first, n, coef, core, clock
    )
    parts = archive(records, coef)
    errors = []
    (
        x,
        route,
        idx,
        _,
        _,
        _,
    ) = blocks.inspect_route(data, core, parts, params, errors)
    pred, _ = blocks.alternatives(data, core, parts, params, x, idx, avg, fixed, errors)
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
    action = forward(data, core, coef, public, calls, design, pred, errors, options)
    assert torch.equal(torch.stack(reader.trace, 1), pred["memory"])
    log, repair = revise(policy, data, core, public, calls, coef, pred, errors)
    for value in pred.values():
        rank(value)
    trust = x[..., 10].tolist()
    details, states = action(records)
    pred["repair_updated"] = repair(records)
    rank(pred["repair_updated"])
    assert reader.states == states[0] and reader.rows == details["rows"]
    assert max(errors) < 1.0e-10
    gold = targets(sealed, pred["memory"])
    z = {
        "search": counts(calls),
        "stream_error": max(errors),
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "checks": calls,
        "options": options,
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

    z.update(
        method=policy.name, log=log, clock=certificate, signals=signals, paths=paths
    )
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
