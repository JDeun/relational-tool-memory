"""Recurrent coupling of actual wire movement and raw bit change."""

import json

import rtm_repair_memodaydory_crownfirfinch as prev
import torch
from rtm_repair_memodaydory_cedarmarshswift import safe477
from rtm_repair_memodaydory_plumstonecurlew import (
    close,
    cost,
    fingerprint,
    fit,
    flat476,
    init,
    initial476,
    prior469,
    project,
    rank,
    read476,
    run_study475,
    step,
    tick,
)

SEEDS = range(452101001, 452101009)
G, S = step.G, step.S
SG = [S[k] for k in G]
INV = [G[k] for k in S]
DEST = torch.tensor([list(range(10)), G, SG, S]).T.contiguous()
LEAVE = DEST != torch.arange(10)[:, None]


def lift478(ab):
    rows = ab.new_zeros(len(ab), 2, 10)
    rows[:, :, step.K] = ab
    return rows.unbind(1)


def routes478(ab, rates, g):
    a, b = lift478(ab)
    u, v, r = rates.T
    m = a * u[:, None]
    n = b * v[:, None]
    h = torch.stack((1 - m - n, m + 0.5 * n, 0.5 * n, torch.zeros_like(n)), 2)
    weights = g[:, None, None] * h + (1 - g[:, None, None]) * h.new_tensor(
        [0.9, 0.05, 0.0, 0.05]
    )
    p = (weights * LEAVE).sum(2)
    return (a - m, b - n, m, h), weights, p, r[:, None].expand_as(p)


def support478(x, obs, weights):
    # Destination collisions remain distinct until the actual movement test.
    look = obs[:, :, DEST]
    a = (x[:, :, :, None] * look).sum((1, 4)) * weights
    b = (x.flip(-1)[:, :, :, None] * look).sum((1, 4)) * weights
    return torch.stack(
        [(q * mask).sum(2) for mask in (~LEAVE, LEAVE) for q in (a, b)], 2
    )


def limits478(p, r):
    return torch.minimum((1 - p) * (1 - r), p * r), torch.minimum(
        (1 - p) * r, p * (1 - r)
    )


def symmetric478(p, r, delta):
    left, right = limits478(p, r)
    return torch.minimum(left, right) * delta


def rates478(p, r, c):
    return r - c / safe477(1 - p), r + c / safe477(p)


def moments478(raw, p, r, c):
    r0, r1 = rates478(p, r, c)
    unnorm = raw * torch.stack((1 - r0, r0, 1 - r1, r1), 2)
    z = unnorm.sum((1, 2))
    assert z.min() > 0
    joint = unnorm / z[:, None, None]
    w = joint.sum(2)
    residual = (
        joint * torch.stack((p * r, -p * (1 - r), -(1 - p) * r, (1 - p) * (1 - r)), 2)
    ).sum(2) - w * c
    return z, w, residual


def sparse478(last, reset, coef, sign, obs, prep, c):
    x, _, _rates, g = last
    (left, mid, m, h), weights, p, r = prep
    r0, r1 = rates478(p, r, c)
    change = torch.where(LEAVE, r1[..., None], r0[..., None])[:, None, :, :, None]
    y = x[:, :, :, None] + change * (x.flip(-1) - x)[:, :, :, None]
    u, vg, _w, s = y.unbind(3)
    mass = y * h[:, None, :, :, None]
    stage = mass[:, :, :, 0] + mass[:, :, G, 1] + mass[:, :, INV, 2]
    short = 0.9 * u + 0.05 * (vg[:, :, G] + s[:, :, S])
    a = u * left[:, None, :, None]
    b = u * mid[:, None, :, None] + (vg * m[:, None, :, None])[:, :, G]
    mix = g[:, None, None, None]
    before = mix * stage + (1 - mix) * short
    weighted = before * obs
    z = weighted.flatten(1).sum(1)
    post = weighted / z[:, None, None, None]
    ra, rb = lift478(reset)
    first = (mix * a + (1 - mix) * short * ra[:, None, :, None]) * obs
    second = (mix * b + (1 - mix) * short * rb[:, None, :, None]) * obs
    ab = step.details473(weighted, first, second, reset)
    signal = (stage * obs).flatten(1).sum(1)
    state = (
        post,
        ab,
        step.rates473(before, post, sign, coef),
        0.05 + 0.9 * g * signal / z,
    )
    return state, z, support478(x, obs, weights)


def dense478(last, reset, coef, sign, obs, prep, c):
    x, table, rates, g = last
    _, _, p, r = prep
    # All 28 phases with a separate source axis, no bit flip until after routing.
    z = x[:, None] * torch.eye(10, dtype=x.dtype)[None, :, None, :, None]
    zero = rates.clone()
    zero[:, 2] = 0.0
    h, d = step.prev.dense_move472(step.uplift(z, table[:, None]), zero)
    mix = g[:, None, None, None, None]
    base = mix * h + (1 - mix) * step.uplift(d, reset[:, None])
    different = torch.arange(10)[:, None] != torch.as_tensor(step.LABEL)[None]
    raw = torch.stack(
        [
            (v * obs[:, None, :, step.LABEL] * mask[None, :, None, :, None]).sum(
                (2, 3, 4)
            )
            for mask in (~different, different)
            for v in (base, base.flip(-1))
        ],
        2,
    )
    end = project(base.flatten(0, 1)).reshape(len(x), 10, 2, 10, 2).sum((2, 4))
    close((end * (~torch.eye(10, dtype=torch.bool))).sum(2), x.sum((1, 3)) * p)
    r0, r1 = rates478(p, r, c)
    rate = torch.where(different, r1[..., None], r0[..., None])[:, :, None, :, None]

    def apply(value):
        return ((1 - rate) * value + rate * value.flip(-1)).sum(1)

    prior = apply(base)
    joint = prior * obs[:, :, step.LABEL]
    norm = joint.flatten(1).sum(1)
    post = project(joint) / norm[:, None, None, None]
    full = torch.where(
        post.sum((1, 3))[:, None, step.LABEL, None] > 0, step.return_table(joint), reset
    )
    signal = (apply(h) * obs[:, :, step.LABEL]).flatten(1).sum(1)
    state = (
        post,
        full,
        step.rates473(project(prior), post, sign, coef),
        0.05 + 0.9 * g * signal / norm,
    )
    return state, norm, raw


def network478(mem, p, w):
    total, count, latest, weight = mem
    f = torch.stack(
        (total / (count + 0.02), count / (count + 1.0), latest / (weight + 0.02), p), 2
    )
    f0 = f * f.new_tensor([0.0, 1.0, 0.0, 1.0])
    mat = w[:40].view(4, 10)

    def layer(x):
        return (x @ mat + w[40:50]).tanh()

    return ((layer(f) - layer(f0)) @ w[50:]).tanh()


def residual478(raw, p, r, c, w, signal):
    return signal


def context478(data, coef, origin, at, size=20, dense=False):
    weights, slices = origin
    start = (slices * weights[:, :, None, None, None]).sum(1)
    reset = step.return_table(start)
    ids = torch.arange(len(start))
    seq = [(*tick(data, ids, t), data[7][ids, t]) for t in range(size)]
    return start, reset, at, seq, dense


def path478(
    context,
    coef,
    w,
    role="live",
    record=False,
    borrow=None,
    evidence=residual478,
    law=symmetric478,
    policy=network478,
):
    start, reset, at, seq, dense = context
    tab0 = reset if dense else step.compact473(reset)
    blank = start.new_zeros(len(at), 10)
    mem = (blank,) * 4
    out, tags, notes, scores = [], [], [], []
    advance = dense478 if dense else sparse478
    last = None
    for t, (sign, mask, tab, obs, basic) in enumerate(seq):
        if role == "noverify":
            obs = basic
        start_mem = (at >= 0) & (t >= at)
        use = (at >= 0) & (t > at)
        if t == 0:
            state, z = initial476(start, reset, coef, sign, obs, dense)
            pred = state[0]
            delta = c = p = r = blank
        else:
            x, phase, rates, g = last
            prep = routes478(step.compact473(phase) if dense else phase, rates, g)
            p, r = prep[-2:]
            delta = policy(mem, p, w)
            if role == "shared":
                delta = (x.sum((1, 3)) * delta).sum(1, keepdim=True).expand_as(p)
            if role == "reverse":
                delta = -delta
            if role == "roll":
                delta = delta.roll(1, 1)
            if role == "zero":
                delta = 0.0 * delta
            if borrow is not None:
                delta = borrow[:, t]
            delta = torch.where(use[:, None], delta, 0.0)
            c = law(p, r, delta)
            state, z, raw = advance(last, tab0, coef, sign, obs, prep, c)
            pred = state[0]
            if role in ("held", "open", "cut"):
                state, z, raw = advance(last, tab0, coef, sign, obs, prep, blank)
                if role == "cut":
                    pred = torch.where(
                        (at + 1 == t)[:, None, None, None], pred, state[0]
                    )
                c = blank
            norm, weight, signal = moments478(raw, p, r, c)
            value = evidence(raw, p, r, c, weight, signal)
            if record:
                close(norm, z)
                close(weight.sum(1), torch.ones_like(z))
                r0, r1 = rates478(p, r, c)
                close((1 - p) * r0 + p * r1, r)
                assert (
                    min(r0.min(), r1.min()) >= -1.0e-12
                    and max(r0.max(), r1.max()) <= 1.0 + 1.0e-12
                )
            fade = 0.0 if role == "last" else 0.85
            update = (mem[0] * fade + value, mem[1] * fade + weight, value, weight)
            write = (start_mem & (at == t)) if role == "freeze" else start_mem
            mem = tuple(
                torch.where(write[:, None], a, b)
                for a, b in zip(update, mem, strict=True)
            )
        last = state
        scores.append(delta)
        ans = read476(pred, mask, tab, dense)
        out.append(ans)
        if record:
            close(state[0].flatten(1).sum(1), torch.ones_like(z))
            note = torch.cat(
                (flat476(state, dense), *mem, p, r, delta, c, z[:, None]), 1
            )
            notes.append(note)
            tags.append(fingerprint(note, ans, reset, start_mem))
    return (
        torch.stack(out, 1),
        tags,
        torch.stack(notes, 1) if record else None,
        torch.stack(scores, 1),
    )


def train478(batch, coef, roles, path):
    data, records, y, at = batch
    context = context478(data, coef, prior469(records, coef), at)
    mask = torch.arange(20)[None] > at[:, None]
    fitted, diary = {}, {}
    for role in roles:

        def objective(w, mode=role):
            p = path(context, coef, w, mode)[0]
            return ((cost(p, y) * mask).sum(1) / mask.sum(1)).mean()

        fitted[role], diary[role] = fit(init(60), objective)
    return fitted, diary, at.tolist()


def experiment478(
    data,
    public,
    calls,
    coef,
    pred,
    errors,
    info,
    previous,
    params,
    method,
    stem,
    roles,
    path,
):
    fitted, diary, training_at = params
    w = fitted["live"]
    at = torch.tensor([v[0] for v in calls])
    ids = torch.arange(len(calls))

    def build(records, controls):
        origin = prior469(records, coef)
        context = context478(data, coef, origin, at)
        live, tags, log, score = path(context, coef, w, record=True)
        ref, _, dense, other = path(
            context478(data, coef, origin, at, dense=True), coef, w, record=True
        )
        errors.extend((close(live, ref), close(log, dense), close(score, other)))
        if controls:
            info["method"] = method
            info[method + "_log"] = log.tolist()
            info[method + "_tags"] = tags
            info[method + "_weights"] = {k: v.tolist() for k, v in fitted.items()}
            info[method + "_training"] = diary
            info[method + "_train_at"] = training_at
            pred["switch"] = live
            pred["switch_check"] = ref
            base = pred["conditional473"]
            tm = torch.arange(20)[None] - at[:, None]
            errors.append(close(live[tm <= 0], base[tm <= 0]))
            for role in roles:
                ans = path(
                    context, coef, w, role, borrow=score if role == "held" else None
                )[0]
                pred[role + "_" + stem] = ans
                origin_pred = pred["skip_a475"] if role == "noverify" else base
                errors.append(close(ans[tm <= 0], origin_pred[tm <= 0]))
                if role == "cut":
                    errors.append(
                        close(ans, torch.where((tm == 1)[:, :, None], live, base))
                    )
                if role in ("held", "open", "freeze", "last"):
                    errors.append(close(ans[tm == 1], live[tm == 1]))
                if role == "zero":
                    errors.append(close(ans, base))
                if role in fitted:
                    alt = path(context, coef, fitted[role], role)[0]
                    pred["fit" + role + "_" + stem] = alt
                    errors.append(close(alt[tm <= 0], origin_pred[tm <= 0]))
            for size in range(1, 21):
                known = torch.where(at < size, at, -1)
                data_short = step.a.prefix471(data, ids, size)
                prefix = context478(data_short, coef, origin, known, size)
                short = path(prefix, coef, w, record=True)
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], live[:, :size])
                    and torch.equal(short[2], log[:, :size])
                )
        return live, tags, log, score

    result = build(public, True)

    def repair(records):
        rank(previous(records))
        clean = [step.a.flip(x[0], x[1]) for x in records]
        fixed = build(clean, False)
        for src, original in ((public, result), (clean, fixed)):
            replay = build(src, False)
            assert original[1] == replay[1] and all(
                torch.equal(original[k], replay[k]) for k in (0, 2, 3)
            )
        info[method + "_restored"] = fixed[1]
        return fixed[0]

    return info, repair


FITS = ("live", "open", "last", "shared")
ROLES = (
    "held",
    "open",
    "shared",
    "last",
    "freeze",
    "reverse",
    "roll",
    "noverify",
    "cut",
    "zero",
)


def fit_a478(batch, coef):
    return prev.fit_c477(batch, coef), *train478(batch, coef, FITS, path478)


def research_a478(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_c477(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["latent477"] = pred.pop("switch")
    pred["latent_check477"] = pred.pop("switch_check")
    return experiment478(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        params,
        "coupled",
        "a478",
        ROLES,
        path478,
    )


def study(seeds):
    return run_study475(seeds, research_a478, fit_a478)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
