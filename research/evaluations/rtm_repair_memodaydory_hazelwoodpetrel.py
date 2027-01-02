"""Change the conditional bit rate once, preserving the population rate."""

import json

import rtm_repair_memodaydory_frostglenrail as first
import torch
from rtm_repair_memodaydory_frostglenrail import (
    CONTROLS,
    FITS,
    a,
    as_json,
    env,
    fit_paths,
    old,
    ratio,
    stage,
    step,
    unfold481,
    v4,
)

SEEDS = range(466501001, 466501009)
HISTORY = {**first.HISTORY, "selector485": first.path}


def redistribute(x, h, score, role, r):
    signal = first.early(x, h, score, role)
    mu = v4((signal * x).flatten(1).sum(1))
    c = torch.where(x > 0.0, signal - mu, 0.0)
    neg = (-c).flatten(1).amax(1).clamp_min(0.05)
    pos = c.flatten(1).amax(1).clamp_min(0.05)
    return 0.9 * c * v4(torch.minimum(r / neg, (1.0 - r) / pos))


def transport(x, phase, reset, rates, g, d, dense, h):
    r = v4(rates[:, 2])
    if dense:
        # Send each of the four cells independently, then aggregate stage mass.
        k = v4(g)
        high = (k * (1.0 - r - d), k * (r + d))
        low = ((1.0 - k) * (1.0 - r - d), (1.0 - k) * (r + d))
        assert min(v.min() for v in (*high, *low)) >= -1.0e-12

        def inputs(m):
            return [
                m * high[0],
                (m * high[1]).flip(-1),
                m * low[0],
                (m * low[1]).flip(-1),
            ]

        together = torch.stack(inputs(x) + inputs(x * h), 1)
        zero = rates.clone()
        zero[:, 2] = 0.0
        stages, quick = step.prev.dense_move472(
            step.uplift(together, phase[:, None]), zero
        )
        prior = stages[:, 0] + stages[:, 1]
        full = prior + step.uplift(quick[:, 2] + quick[:, 3], reset)
        signed = a.project(stages[:, 4] + stages[:, 5]) + quick[:, 6] + quick[:, 7]
        return a.project(full), a.project(prior), signed, full
    else:

        def move(m):
            switched = m * (r + d)
            cur = m - switched + switched.flip(-1)
            high, low, long, mid = step.distribute473(
                cur, phase, rates * rates.new_tensor([1.0, 1.0, 0.0])
            )
            prior = v4(g) * high
            quick = v4(1.0 - g) * low
            return prior + quick, prior, long, mid, quick

        before, hi, long, mid, short = move(x)
        signed = move(x * h)[0]
        l, b = a.lift478(reset)
        return (
            before,
            hi,
            signed,
            (
                v4(g) * long + short * l[:, None, :, None],
                v4(g) * mid + short * b[:, None, :, None],
            ),
        )


def advance(last, h, reset, obs, tau, coef, sign, dense):
    x, phase, rates, g = last
    r = v4(rates[:, 2])
    assert (x * tau).flatten(1).sum(1).abs().max() < 1.0e-10
    assert (tau + 0.9 * r).min() >= -1.0e-10 and (0.9 * (1 - r) - tau).min() >= -1.0e-10
    before, hi, amount, detail = transport(x, phase, reset, rates, g, tau, dense, h)
    mass = before * obs
    z = mass.flatten(1).sum(1)
    assert z.min() > 0.0
    post = mass / v4(z)
    if dense:
        avail = post.sum((1, 3))[:, None, step.LABEL, None] > 0.0
        phase = torch.where(
            avail, step.return_table(detail * obs[:, :, step.LABEL]), reset
        )
    else:
        phase = step.details473(mass, detail[0] * obs, detail[1] * obs, reset)
    weight = (hi * obs).flatten(1).sum(1) / z
    state = post, phase, step.rates473(before, post, sign, coef), 0.05 + 0.9 * weight
    return state, ratio(amount * obs, mass), z, before


def path(context, coef, w, role="live", record=False, *, decide=redistribute):
    start, table, at, seq, dense = context
    reset = table if dense else step.compact473(table)
    out, raw, logs = [], [], []
    for t, (sign, mask, tab, obs, basic) in enumerate(seq):
        if role == "noverify":
            obs = basic
        if t == 0:
            state, z = a.initial476(start, table, coef, sign, obs, dense)
            h = torch.zeros_like(state[0])
            tau = torch.zeros_like(h)
        else:
            state, h, z, before = advance(state, h, reset, obs, tau, coef, sign, dense)
            if (at == t).any():
                missing = before * basic
                missing = missing / v4(missing.flatten(1).sum(1))
                x = state[0]
                tag = ratio(x - missing, x + missing)
                if role == "noverify":
                    tag = torch.zeros_like(tag)
                h = torch.where(v4(at == t), tag, h)
        x = state[0]
        p = a.read476(x, mask, tab, dense)
        # This decision never takes a future observation or a target.
        _, dev, log, _ = old.score_b483(x, h, mask, tab, dense, w, "live")
        score = unfold481(log[:, 4:], x)
        tau = torch.where(
            v4((at >= 0) & (t == at + 1)),
            decide(x, h, score, role, state[2][:, 2]),
            0.0,
        )
        use = (at >= 0) & (t >= at + 2)
        xp = x if role == "pure" else x * (1.0 + 0.45 * dev * v4(use))
        state = xp, *state[1:]
        value = a.read476(xp, mask, tab, dense)
        out.append(p if role == "prior" else value)
        raw.append(p)
        if record:
            assert max(tau.abs().max(), h.abs().max()) < 1.0 + 1.0e-10
            assert (
                xp.min() >= -1.0e-12
                and (xp.flatten(1).sum(1) - 1.0).abs().max() < 1.0e-10
            )
            logs.append(
                torch.cat(
                    (a.flat476(state, dense), h.flatten(1), tau.flatten(1), z[:, None]),
                    1,
                )
            )
    val = torch.stack(out, 1)
    pre = torch.stack(raw, 1)
    trace = torch.stack(logs, 1) if record else None
    if role == "open":
        base = path(context, coef, w, "none", False, decide=decide)[0]
        val = torch.where(
            (torch.arange(len(seq))[None, :] == at[:, None] + 2)[:, :, None], val, base
        )
    return val, pre, trace


def effect(context, trace, p0, p1):
    # Independent expansion: change one source at a time in the
    # four observable outcome masses. The shift is linear before normalization.
    _start, _, at, seq, _ = context
    ids = torch.arange(len(at))
    row = trace[ids, at + 1]
    x = row[:, :40].reshape(-1, 2, 10, 2)
    ab = row[:, 40:58].reshape(-1, 2, 9)
    rates, g = row[:, 58:61], row[:, 61]
    h = row[:, 62:102].reshape_as(x)
    tau = row[:, 102:142].reshape_as(x)
    _, mask, tab, obs, _ = [
        torch.stack(q, 1)[ids, at + 2] for q in zip(*seq, strict=True)
    ]
    active = torch.arange(20).reshape(1, 10, 2).expand(len(x), -1, -1)
    slots = torch.stack(
        (active, torch.where(mask[:, :, None], active.flip(2), active)), 1
    )
    read = tab[ids[:, None], slots.flatten(1)].reshape(*x.shape, 4)
    z0 = p0[1]
    v = read * obs[..., None] / z0[:, None, None, None, None]
    f = v[:, :, :, 0] - v[:, :, :, 1]
    _, weights, _, _ = a.routes478(ab, rates, g)
    change = -weights
    cross = (change[:, None, :, :, None] * f[:, :, a.DEST]).sum(3)
    D = (torch.stack((cross, -cross), 3) * x[..., None]).reshape(len(x), 40, 4)
    unit = v4(0.9 * (1.0 - rates[:, 2])).expand_as(x)
    bottom = v4(-0.9 * rates[:, 2]).expand_as(x)
    d = tau.flatten(1)
    un = p0[0] + (D * d[..., None]).sum(1)
    scale = un.sum(1)
    assert scale.min() >= 0.1 - 1.0e-10
    error = max(
        a.close(un / scale[:, None], p1), a.close(scale, trace[ids, at + 2, -1] / z0)
    )
    return {
        "cross": D,
        "upper": unit.flatten(1),
        "lower": bottom.flatten(1),
        "actual": d,
        "tags": h.flatten(1),
        "tau": tau.flatten(1),
        "error": error,
    }


@torch.no_grad()
def study(seeds, runner=path, roles=FITS, controls=CONTROLS, history=HISTORY):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = env.a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = env.a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    clock = env.Conditional()
    batch, source, certificate = env.examples(first, n, coef, core, clock)
    params, journal, _, fixed, _ = env.train(
        first, n, core, coef, env.learned.Design(), source
    )
    fits = fit_paths(batch, coef, roles, runner, history)
    train_at = batch[-1].tolist()
    del batch, source
    data, skip, locked, records, calls, *_ = env.acquire(first, n, coef, core, clock)
    assert torch.equal(data[7], skip[3])
    ids = torch.arange(n * 8)
    at = torch.tensor([v[0] for v in calls])
    assert at.min() >= 2 and at.max() <= 16
    public = [rec[0] for rec in records]
    origin = a.prior469(public, coef)
    ctx = a.context478(data, coef, origin, at)
    w = fits["live"][0]
    p, pre, trace = runner(ctx, coef, w, record=True)
    full = runner((*ctx[:-1], True), coef, w, record=True)
    errors = [a.close(x, y) for x, y in zip((p, pre, trace), full, strict=True)]
    base = step.compact_path473(data, coef, origin)[0]
    pred = {"live": p, "before": pre, "external": full[0], "base": base}
    for key in controls:
        pred[key] = runner(ctx, coef, w, key)[0]
    for key in roles:
        if key != "live":
            pred["fit_" + key] = runner(ctx, coef, fits[key][0], key)[0]
    for key, model in history.items():
        pred[key] = model(ctx, coef, fits[key][0])[0]
    parts = env.archive(records, coef)
    features = env.blocks.stream(data, core, parts)[0]
    for k in ("adapter", "output"):
        offset = env.blocks.residual(features, params[k])
        pred[k] = env.blocks.expert(features, params["blocks"], fixed, offset, k)
    pred["adjust"] = env.blocks.b.forward(data, core, "full", 0)
    pred["direct"] = env.mix(
        features, env.blocks.gate(features, params["direct"]).sigmoid()
    )
    pred["phase112"] = stage.causefree469(data, coef, origin, at)
    pred["stage_full"] = stage.stages_reference469(
        data, core, coef, origin, at, "full"
    )[0]
    tm = torch.arange(20)[None] - at[:, None]
    errors.extend(
        (
            a.close(pred["prior"], pre),
            a.close(p[tm <= 1], base[tm <= 1]),
            a.close(pred["open"][tm == 2], p[tm == 2]),
            a.close(pred["open"][tm != 2], pred["none"][tm != 2]),
        )
    )
    ref = runner(ctx, coef, w, "none", True)
    errors.append(a.close(ref[1][tm == 2], base[tm == 2]))
    point = (ref[1][ids, at + 2], ref[2][ids, at + 2, -1])
    probe = effect(ctx, trace, point, pre[ids, at + 2])
    errors.append(probe["error"])
    for length in range(1, 21):
        visible = step.a.prefix471(data, ids, length)
        known = torch.where(at < length, at, -1)
        short = runner(
            a.context478(visible, coef, origin, known, length), coef, w, record=True
        )
        assert all(
            torch.equal(prev[:, :length], current)
            for prev, current in zip((p, pre, trace), short, strict=True)
        )
    clean = [step.a.flip(r[0], r[1]) for r in records]

    def replay(recs):
        c = a.context478(data, coef, a.prior469(recs, coef), at)
        return runner(c, coef, w, record=True)

    repair = replay(clean)
    for src, previous in ((public, (p, pre, trace)), (clean, repair)):
        assert all(
            torch.equal(v, z) for v, z in zip(replay(src), previous, strict=True)
        )
    pred["repair"] = repair[0]
    for q in pred.values():
        env.rank(q)
    assert max(errors) < 1.0e-10
    gold = env.targets(locked, p)
    return as_json(
        {
            "first": first,
            "n": n,
            "coef": coef,
            "common": core,
            "train_at": train_at,
            "fitted": fits,
            "clock": certificate,
            "initial": origin,
            "sequence": ctx[3],
            "checks": calls,
            "damage": [sum(bits) for _, bits, _ in records],
            "trace": trace,
            "errors": errors,
            "probe": probe,
            "predictions": pred,
            "gold": gold,
            "adapter_training": journal,
        }
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
