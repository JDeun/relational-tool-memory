"""Test the entire budget-balanced routing family with shared rates."""

import json

import rtm_repair_memodaydory_meadowashlark as a
import torch
from rtm_repair_memodaydory_goldbirchrail import edges466, read466
from rtm_repair_memodaydory_meadowashlark import (
    allocation471,
    arena,
    before_check471,
    blind470,
    close,
    compress471,
    dense_flow471,
    expand467,
    fingerprint,
    fork469,
    normalize,
    phase,
    prior469,
    tick,
)
from rtm_repair_memodaydory_orchardcloudauk import (
    advance_phase469,
    rates469,
    read_phase469,
)

SEEDS = range(438301001, 438301009)


def initial471(init, dense):
    q, p = init
    n = len(p)
    u = p.sum(3).unsqueeze(2) * p.new_tensor(arena.base.MASS)[None, None, :, None, None]
    v = u, arena.norm(p, 3), p.new_zeros(n, 6, 9, 2), p.new_zeros(n, 6, 2, 2, 28)
    if dense:
        state = (
            expand467(tuple(x.flatten(0, 1) for x in v))
            .unflatten(0, (n, 6))
            .repeat_interleave(2, 1),
        )
    else:
        state = (p.clone(), *v)
    return q.repeat_interleave(2, 1) * 0.5, state


def opening471(data, t, core, coef, when, initial, trace, dense):
    mass, live = initial
    ids = (when >= t).nonzero().flatten()
    if not len(ids):
        return None
    n = len(ids)
    width = 12 if dense else 6
    prior = mass[ids]
    cur = tuple(v[ids].flatten(0, 1) for v in live)
    which = ids.repeat_interleave(width)
    sign, mask, tab, obs = tick(data, which, t)
    if dense:
        all_moved, raw, z, edge = fork469(cur[0], obs, core, sign, coef)
        j = torch.arange(len(which))
        joint = all_moved[j, j % 2]
        answer = read466(raw, mask, tab)
    else:
        x, y, rest, pre, raw, z, edge = blind470(cur, obs, core, sign, coef)
        answer = read466(
            raw.flatten(0, 1), mask.repeat_interleave(2, 0), tab.repeat_interleave(2, 0)
        )
    post = normalize(prior * z.view(n, 12))
    trace[ids, t] = (post[:, :, None] * answer.view(n, 12, 4)).sum(1)
    keep = when[ids] > t
    if keep.any():
        ix = keep.repeat_interleave(width)
        pair = post[keep].reshape(-1, 2)
        gain = pair.sum(1, keepdim=True)
        rate = pair.new_full((len(pair),), 0.95)
        if dense:
            w, v = dense_flow471(
                pair / gain,
                joint[ix],
                edge[ix],
                rate,
                core,
                t == 0,
                False,
                "erase",
                None,
            )
            buf = (v,)
        else:
            w, buf = compress471(
                pair / gain,
                x[ix],
                y[ix],
                rest[ix],
                pre[ix],
                edge[ix],
                rate,
                core,
                t == 0,
            )
        rows = ids[keep]
        mass[rows] = (w * gain).view(-1, 12)
        for out, v in zip(live, buf, strict=True):
            out[rows] = v.unflatten(0, (-1, width))
    take = ~keep
    if not take.any():
        return None
    rows = ids[take]
    ix = take.repeat_interleave(width)
    q = before_check471(
        prior[take], data[7][which[ix], t], tuple(v[ix] for v in cur), dense
    )
    beta = post[take].view(-1, 6, 2)
    b = beta.sum(2)
    assert b.min() > 0
    rate = allocation471(q, b, "evidence")
    pi = prior.new_tensor(arena.base.MASS)[None, :, None, None, None]
    if dense:
        left = joint[ix][::2].sum(1)
        right = joint[ix][1::2]
    else:
        left = rest[ix]
        right = (x[ix].unsqueeze(4) * y[ix].unsqueeze(2)).sum(1)
    # Reset the incoming mass from h=0 only, before it joins the h=1 origins.
    p = (beta[:, :, 0] / b).flatten()[:, None, None, None, None]
    on = p * pi * left[:, None] + (1 - p) * right
    on = on.unflatten(0, (len(rows), 6))
    off = on.sum(2)
    ref = (off * b[:, :, None, None, None]).sum(1)
    return rows, off, on, ref, b, rate


def join471(off, on, b, rate):
    left = (off * (b * (1 - rate))[:, :, None, None, None]).sum(1)
    right = (on * (b * rate)[:, :, None, None, None, None]).sum(1)
    return torch.cat((left[:, None], right), 1)


def shared471(ref, obs, sign, core, coef):
    prior = ref.new_tensor(arena.base.MASS)
    weighted = ref * obs
    z = weighted.flatten(1).sum(1)
    assert z.min() > 0
    post = weighted / z[:, None, None, None]
    u, v, r = rates469(ref, post, sign, coef).T
    params = z.new_tensor(core)
    rho = (
        0.5
        * params[2].sigmoid()
        * (
            params[3] + (2 * z - 1) * params[4] + prior.square().sum() * params[5]
        ).sigmoid()
    )
    moved = advance_phase469(post, u, v)
    target = moved + r[:, None, None, None] * (moved.flip(-1) - moved)
    return target, (u, v, r, rho)


def unshared471(current, post, z, sign, core, coef):
    prev = current[:, 1:].sum(1)
    mass = prev.flatten(1).sum(1)
    mass0 = 1 - mass
    n0 = z[:, 0]
    n1 = z[:, 1:].sum(1)
    pre0 = current[:, 0] / mass0[:, None, None, None]
    post0 = post[:, 0] / n0[:, None, None, None]
    pre1 = prev / mass[:, None, None, None]
    post1 = post[:, 1:].sum(1) / n1[:, None, None, None]
    u, v, r = rates469(pre0, post0, sign, coef).T
    a1, b1, _ = rates469(pre1, post1, sign, coef).T
    old = current[:, 1:].flatten(2).sum(2) / mass[:, None]
    new = z[:, 1:] / n1[:, None]
    params = mass.new_tensor(core)
    f = torch.stack(
        (
            torch.ones_like(n1),
            2 * n1 / mass - 1,
            new.square().sum(1),
            (new - old).abs().sum(1),
        ),
        1,
    )
    rho = 0.5 * params[2].sigmoid() * (f @ params[3:]).sigmoid()
    return (u, v, r, rho), a1, b1


def tail471(current, obs, cols, sign, core, coef, rates, kind, local=False):
    weighted = current * obs[:, None]
    z = weighted.flatten(2).sum(2)
    norm = z.sum(1)
    assert norm.min() > 0
    ans = (weighted.sum(1).flatten(1)[:, None] @ cols).squeeze(1)
    if local:
        rates, au, av = unshared471(current, weighted, z, sign, core, coef)
    else:
        au, av = rates[:2]
    u, v, r, rho = rates
    pi = current.new_tensor(arena.base.MASS)[None, :, None, None, None]
    asleep = advance_phase469(weighted[:, :1], u, v)
    off = asleep + r[:, None, None, None, None] * (asleep.flip(-1) - asleep)
    active = advance_phase469(weighted[:, 1:], au, av)
    back = pi * active.sum(1, keepdim=True)
    active = active + rho[:, None, None, None, None] * (back - active)
    edge = edges466(current, core, sign)[:, :, :, None, None]
    if kind == "r":
        edge = r[:, None, None, None, None]
    elif kind == "mean":
        edge = (edge * pi).sum(1, keepdim=True)
    elif kind == "inverse":
        edge = 0.84 - edge
    else:
        assert kind == "f"
    on = active + edge * (active.flip(-1) - active)
    fresh = torch.cat(
        (0.95 * off + 0.05 * on.sum(1, keepdim=True), 0.95 * on + 0.05 * off * pi), 1
    )
    return fresh, ans, norm


def external471(state, obs, mask, tab, sign, core, rates):
    # Explicitly enumerate both states and nine causes without dropping
    # even the disabled causes. Only the 0->1 transition erases them.
    u, v, r, rho = rates
    pi = state.new_tensor(arena.base.MASS)[None, :, None, None, None]
    joint = state * obs[:, None, None]
    joint = joint / joint.flatten(1).sum(1)[:, None, None, None, None, None]
    answer = read466(read_phase469(joint.sum((1, 2))), mask, tab)
    left, right = advance_phase469(joint, u, v).unbind(1)
    left = (1 - r[:, None, None, None, None]) * left + r[
        :, None, None, None, None
    ] * left.flip(-1)
    right = (1 - rho[:, None, None, None, None]) * right + rho[
        :, None, None, None, None
    ] * pi * right.sum(1, keepdim=True)
    edge = edges466(state, core, sign)[:, :, :, None, None]
    right = right * (1 - edge) + (right * edge).flip(-1)
    mix = torch.stack(
        (
            0.95 * left + 0.05 * right,
            0.95 * right + 0.05 * left.sum(1, keepdim=True) * pi,
        ),
        1,
    )
    return mix, answer


def columns471(mask, tabs):
    cols = tabs.view(len(mask), 10, 2, 4)
    reverse = torch.where(mask[:, :, None, None], cols.flip(2), cols)
    return torch.stack((cols, reverse), 1)[:, :, phase.LABEL].reshape(len(mask), 112, 4)


def bridge471(
    data,
    core,
    coef,
    init,
    when,
    route="evidence",
    kind="f",
    local=False,
    dense=False,
    basis=False,
    size=20,
):
    # Branches used by the bound are never inputs to the candidate.
    assert not (dense and (local or basis))
    mass, live = initial471(init, dense)
    n = len(mass)
    trace = mass.new_zeros(n, size, 4)
    ref = mass.new_zeros(n, 2, 28, 2)
    pi = mass.new_tensor(arena.base.MASS)[None, :, None, None, None]
    if dense:
        state = mass.new_zeros(n, 2, 9, 2, 28, 2)
    elif basis:
        state = mass.new_zeros(n, 12, 10, 2, 28, 2)
    else:
        state = mass.new_zeros(n, 10, 2, 28, 2)
    response = mass.new_zeros(n, size, 6, 2, 4) if basis else None
    tags = []
    for t in range(size):
        join = opening471(data, t, core, coef, when, (mass, live), trace, dense)
        if join is not None:
            ids, off, on, w, b, rate = join
            ref[ids] = w
            if route == "flat":
                rate = torch.full_like(rate, 0.5)
            elif route == "reverse":
                rate = 1 - rate
            else:
                assert route == "evidence"
            if dense:
                pair = join471(off, on, b, rate)
                state[ids] = torch.stack((pi * pair[:, :1], pair[:, 1:]), 1)
            elif basis:
                state[ids, ::2, 0] = off
                state[ids, 1::2, 1:] = on
            else:
                state[ids] = join471(off, on, b, rate)
        rows = (when < t).nonzero().flatten()
        if len(rows):
            sign, mask, tab, public = tick(data, rows, t)
            obs = public[:, :, phase.LABEL, :]
            ref[rows], rates = shared471(ref[rows], obs, sign, core, coef)
            if dense:
                state[rows], trace[rows, t] = external471(
                    state[rows], obs, mask, tab, sign, core, rates
                )
            else:
                cols = columns471(mask, tab)
                x = state[rows]
                if basis:
                    x = x.flatten(0, 1)
                    obs, cols, sign, *rates = [
                        v.repeat_interleave(12, 0) for v in (obs, cols, sign, *rates)
                    ]
                updated, ans, z = tail471(
                    x, obs, cols, sign, core, coef, rates, kind, local
                )
                if basis:
                    # One common scale across all twelve basis vectors.
                    z = z.view(-1, 12).mean(1)
                    response[rows, t] = ans.view(-1, 6, 2, 4) / z[:, None, None, None]
                    state[rows] = (
                        updated.unflatten(0, (-1, 12))
                        / z[:, None, None, None, None, None]
                    )
                else:
                    state[rows] = updated / z[:, None, None, None, None]
                    trace[rows, t] = ans / z[:, None]
        tags.append(fingerprint(*live, mass, ref, state, trace[:, t]))
    return trace, tags, state, ref, response


MODES471 = {
    "flat_b471": ("flat", "f", False),
    "opposite_b471": ("reverse", "f", False),
    "null_b471": ("evidence", "r", False),
    "null_flat471": ("flat", "r", False),
    "mean_b471": ("evidence", "mean", False),
    "mean_flat471": ("flat", "mean", False),
    "invert_b471": ("evidence", "inverse", False),
    "own_b471": ("evidence", "f", True),
    "own_flat471": ("flat", "f", True),
    "own_null471": ("evidence", "r", True),
    "own_null_flat471": ("flat", "r", True),
}


def research_b471(data, core, public, calls, coef, pred, errors):
    info, prior_repair = a.research471(data, core, public, calls, coef, pred, errors)
    info["method"] = "common"
    when = torch.tensor([c[0] for c in calls])
    index = torch.arange(len(when))
    for k, to in (
        ("switch", "evidence471"),
        ("switch_full", "dense_a471"),
        ("switch_check", "check_a471"),
    ):
        pred[to] = pred.pop(k)

    def build(records, controls):
        init = prior469(records, coef)

        def run(**kw):
            return bridge471(data, core, coef, init, when, **kw)

        path, tags, buf, ref, _ = run()
        direct = run(dense=True)
        errors.extend(
            [
                close(path, direct[0]),
                close(buf[:, 0], direct[2][:, 0].sum(1)),
                close(buf[:, 1:], direct[2][:, 1]),
                close(ref, direct[3]),
            ]
        )
        if controls:
            info.update(common_tags=tags)
            pred["switch"] = path
            pred["switch_check"] = direct[0]
            for k, (route, kind, local) in MODES471.items():
                pred[k] = run(route=route, kind=kind, local=local)[0]
            errors.append(close(pred["null_b471"], pred["null_flat471"]))
            raw = run(basis=True)[4]
            info["basis"] = raw.tolist()
            for i, t in enumerate(when.tolist()):
                for k in ("evidence471", *MODES471):
                    close(path[i, : t + 2], pred[k][i, : t + 2])
                assert raw[i, : t + 1].abs().max() == 0
                _, b, rate = raw.new_tensor(info["evidence"][i])
                for lam, key in (
                    (rate, "switch"),
                    (1 - rate, "opposite_b471"),
                    (rate * 0.0 + 0.5, "flat_b471"),
                ):
                    scores = torch.stack((b * (1 - lam), b * lam), 1)
                    out = normalize(
                        (raw[i, t + 1 :] * scores[None, :, :, None]).sum((1, 2))
                    )
                    errors.append(close(out, pred[key][i, t + 1 :]))
            for size in range(1, 21):
                short = bridge471(
                    a.prefix471(data, index, size), core, coef, init, when, size=size
                )
                assert short[1] == tags[:size] and torch.equal(short[0], path[:, :size])
        return path, tags

    path, tags = build(public, True)

    def repair(records):
        check = prior_repair(records)
        a.rank(check)
        clean = [a.flip(v[0], v[1]) for v in records]
        fixed, restored = build(clean, False)
        for src, original, expected in ((public, path, tags), (clean, fixed, restored)):
            replay, got = build(src, False)
            assert expected == got and torch.equal(replay, original)
        info["common_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return a.study(seeds, experiment=research_b471)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
