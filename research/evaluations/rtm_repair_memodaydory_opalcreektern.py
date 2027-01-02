"""Use prior reliability and observed disagreement to commit to one transition."""

import json

import rtm_repair_memodaydory_glassmeadowkestrel as m
import torch
from rtm_repair_memodaydory_glassmeadowkestrel import a, env, step, v4

SEEDS = range(468301001, 468301009)
ROLES = {"live": (), "additive": (7,), "no_past": (1, 7), "no_delta": (2, 4, 6, 7)}


def inputs(r, p, n, qp, qn, g):
    order = torch.argsort(qn, dim=1, descending=True, stable=True)
    delta = (qp - qn).gather(1, order)
    d = delta[:, 0] - delta[:, 1]
    return torch.cat(
        (m.cues(r, p, n, qp, qn), torch.stack((2 * g - 1, d, (2 * r - 1) * d), 1)), 1
    )


def policy(f, w, role):
    mask = torch.ones_like(w)
    mask[list(ROLES.get(role, ()))] = 0
    return (2 * (f * (w * mask)).sum(1)).sigmoid()


def choose(f, w, role):
    p = policy(f, w, role)
    if role == "long":
        return torch.ones_like(p, dtype=torch.bool), p
    if role == "short":
        return torch.zeros_like(p, dtype=torch.bool), p
    return (p < 0.5 if role == "inverse" else p >= 0.5), p


def fast(x, rates):
    q = step.bit473(x, rates[:, 2])
    return 0.9 * q + 0.05 * (q[:, :, a.G] + q[:, :, a.S])


def long_path(x, ab, rates):
    a0, b0 = a.lift478(ab)
    u, v, r = rates.T
    q = step.bit473(x, r)
    first = q * a0[:, None, :, None]
    mid = q * b0[:, None, :, None]
    left = first * v4(u)
    moved = mid * v4(v)
    rem = (q - left) - moved
    second = [a.G[k] for k in a.S]
    return (
        rem + (left + 0.5 * moved)[:, :, a.G] + 0.5 * moved[:, :, second],
        first - left,
        (mid - moved) + left[:, :, a.G],
    )


def direct(x, ab, rates, hi):
    # Direct calculation by summing incoming masses, without forming a second route.
    u, v, r = rates.T
    q = (1.0 - v4(r)) * x + v4(r) * x.flip(-1)
    if not hi:
        return 0.90 * q + 0.05 * q[:, :, a.G] + 0.05 * q[:, :, a.S], None, None
    left, right = a.lift478(ab)
    b = left[:, None, :, None] * q
    c = right[:, None, :, None] * q
    early = b * (1.0 - v4(u))
    later = c * (1.0 - v4(v)) + (b * v4(u))[:, :, a.G]
    half = 0.5 * v4(v) * c
    last = (q - b - c) + half[:, :, a.G] + half[:, :, a.G][:, :, a.S]
    return early + later + last, early, later


def branch(state, ii, reset, sign, coef, obs, high, kind):
    x, ab, rates, _ = state
    x, ab, rates = x[ii], ab[ii], rates[ii]
    if kind == "direct":
        prior, left, mid = direct(x, ab, rates, high)
    elif high:
        prior, left, mid = long_path(x, ab, rates)
    else:
        prior = fast(x, rates)
    cur, _ = m.summarize(prior, obs[ii])
    phase = (
        step.details473(prior * obs[ii], left * obs[ii], mid * obs[ii], reset[ii])
        if high
        else torch.zeros_like(ab)
    )
    return cur, phase, step.rates473(prior, cur, sign[ii], coef)


def reference(state, ii, table, sign, coef, obs, high):
    x, ab, rates, _ = state
    lift = table[ii].clone()
    a0, b0 = a.lift478(ab[ii])
    lift[:, 0, :9, 0] = a0[:, step.K]
    lift[:, 0, 9:18, 0] = b0[:, step.FIRST]
    lift[:, 0, 18:, 0] = 1.0 - a0 - b0
    # In the reference we deliberately compute both paths, then select one.
    h, d = step.prev.dense_move472(step.uplift(x[ii], lift)[:, None], rates[ii])
    joint = h[:, 0] if high else step.uplift(d[:, 0], table[ii])
    before = a.project(joint)
    mass = joint * obs[ii][:, :, step.LABEL]
    cur = a.project(mass) / v4(mass.flatten(1).sum(1))
    den = cur.sum((1, 3))
    whole = torch.where(
        den[:, None, step.LABEL, None] > 0, step.return_table(mass), table[ii]
    )
    phase = step.compact473(whole) if high else torch.zeros_like(ab[ii])
    return cur, phase, step.rates473(before, cur, sign[ii], coef)


def front(state, ii, reset, sign, coef, obs):
    x, ab, rates, g = [v[ii] for v in state]
    before, p, phase, like, _, z = step.observe473(x, ab, reset[ii], rates, g, obs[ii])
    return (
        p,
        phase,
        step.rates473(before, p, sign[ii], coef),
        0.05 + 0.9 * g * like / z,
    ), before


def roll(ctx, coef, r, w, role="live", kind="internal"):
    start, table, at, seq, _ = ctx
    reset = step.compact473(table)
    dec = torch.full_like(at, -1)
    out, trace = [], []
    for t, (sign, mask, tab, obs, basic) in enumerate(seq):
        log = start.new_zeros(len(start), 9)
        if t == 0:
            state, _ = a.initial476(start, table, coef, sign, obs, False)
        else:
            new = tuple(torch.empty_like(v) for v in state)
            pending = (dec < 0).nonzero().flatten()
            if len(pending):
                part, before = front(state, pending, reset, sign, coef, obs)
                for target, source in zip(new, part, strict=True):
                    target[pending] = source
            for pick in (0, 1):
                ii = (dec == pick).nonzero().flatten()
                if not len(ii):
                    continue
                if kind == "expanded":
                    used = reference(state, ii, table, sign, coef, obs, bool(pick))
                else:
                    used = branch(state, ii, reset, sign, coef, obs, bool(pick), kind)
                for target, source in zip(new[:3], used, strict=True):
                    target[ii] = source
                new[3][ii] = float(pick)
            state = new
            if len(pending):
                local = (at[pending] == t).nonzero().flatten()
                if len(local):
                    ii = pending[local]
                    p = state[0][ii]
                    n, _ = m.summarize(before[local], basic[ii])
                    qp, qn = [a.read476(z, mask[ii], tab[ii], False) for z in (p, n)]
                    f = inputs(r[ii], p, n, qp, qn, state[3][ii])
                    select, prob = choose(f, w, role)
                    dec[ii] = select.long()
                    log[ii] = torch.cat((f, prob[:, None]), 1)
        out.append(a.read476(state[0], mask, tab, False))
        trace.append(
            torch.cat((a.flat476(state, False), log, dec.to(start)[:, None]), 1)
        )
    return torch.stack(out, 1), torch.stack(trace, 1)


def run486(data, coef, origin, at, w, role="live", kind="internal", size=20):
    return roll(
        a.context478(data, coef, origin, at, size), coef, origin[0][:, 0], w, role, kind
    )


def train_cases(batch, coef):
    data, public, y, at = batch
    origin = a.prior469(public, coef)
    keep = torch.arange(20)[None, :] > at[:, None]
    scores = []
    for strategy in ("long", "short"):
        p, tr = run486(data, coef, origin, at, env.init(8), strategy)
        scores.append((env.cost(p, y) * keep).sum(1) / keep.sum(1))
    f = tr[torch.arange(len(at)), at, 62:70]
    return f, *scores


def fit(batch, coef):
    f, h, s = train_cases(batch, coef)
    fits = {}
    for role in ROLES:

        def objective(w, role=role):
            prob = policy(f, w, role)
            return (prob * h + (1 - prob) * s).mean()

        fits[role] = env.fit(env.init(8), objective)
    fits["blend"] = m.fit(batch, coef)["live"]
    return fits


def validate(data, coef, origin, at, records, fits, pred, errors):
    w = fits["live"][0]
    p, tr = run486(data, coef, origin, at, w)
    pred["live"] = p
    for role in ("long", "short", "inverse", "additive", "no_delta", "no_past"):
        weight = fits[role][0] if role in fits else w
        pred[role] = run486(data, coef, origin, at, weight, role)[0]
    pred["blend"] = m.run486(data, coef, origin, at, fits["blend"][0])[0]
    ids = torch.arange(len(at))
    hi = tr[ids, at, -1].bool()
    fixed = torch.where(hi[:, None, None], pred["long"], pred["short"])
    when = torch.arange(20)[None, :] - at[:, None]
    errors.extend((a.close(fixed, p), a.close(pred["V"][when <= 0], p[when <= 0])))
    for method in ("direct", "expanded"):
        q, raw = run486(data, coef, origin, at, w, kind=method)
        pred["matched" if method == "direct" else method] = q
        errors.extend((a.close(q, p), a.close(tr, raw)))
        for key in ("long", "short"):
            ref = run486(data, coef, origin, at, w, key, method)[0]
            errors.append(a.close(ref, pred[key]))
    (repair, rt), clean = m.check_replay(
        data, coef, origin, at, records, w, (p, tr), run486
    )
    pred["repair"] = repair
    assert torch.equal(tr[:, :, -1] < 0, when < 0)
    assert torch.equal(
        tr[:, :, -1][when >= 0], hi[:, None].expand_as(when)[when >= 0].to(tr)
    )
    assert (
        tr[:, :, :62].min() > -1.0e-10
        and (tr[:, :, :40].sum(2) - 1.0).abs().max() < 1.0e-10
    )
    return {"trace": tr, "corrected": clean, "repair_trace": rt}


def study(seeds):
    return m.study(seeds, fit, validate)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
