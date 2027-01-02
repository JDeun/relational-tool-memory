"""Can confidence in the past and information in one verification be separated?"""

import json

import torch
from rtm_repair_memodaydory_frostglenrail import a, as_json, env, stage, step, v4
from rtm_repair_memodaydory_mistydalecrow import decide485

SEEDS = range(468101001, 468101009)
FITS = ("live", "no_past", "no_delta", "constant")
M = {
    "live": [1, 1, 1, 1, 1],
    "no_past": [1, 0, 1, 1, 1],
    "no_delta": [1, 1, 0, 1, 0],
    "constant": [1, 0, 0, 0, 0],
}


def margin(x):
    u, v = x.topk(2, 1).values.T
    return u - v


def cues(r, p, n, qp, qn):
    tv = 0.5 * (p - n).abs().flatten(1).sum(1)
    return torch.stack(
        (
            torch.ones_like(r),
            2 * r - 1,
            2 * tv - 1,
            2 * qn.square().sum(1) - 1,
            margin(qp) - margin(qn),
        ),
        1,
    )


def gate(f, w, role):
    if role == "full":
        return f[:, 0]
    if role == "skip":
        return f[:, 0] * 0.0
    if role == "threshold":
        return (f[:, 1] < 0).to(f)
    z = ((w * f.new_tensor(M.get(role, M["live"]))) * f).sum(1)
    v = (2 * z).sigmoid()
    return 1 - v if role == "inverse" else v


def summarize(prior, obs):
    mass = prior * obs
    z = mass.flatten(1).sum(1)
    assert z.min() > 0
    return mass / v4(z), z


def advance(last, reset, entry, coef, active, r, w, role, kind):
    sign, mask, tab, obs, basic = entry
    x, ab, rates, g = last
    dense = kind == "expanded"
    weight = v4(g)
    if dense:
        h, d = step.prev.dense_move472(step.uplift(x, ab)[:, None], rates)
        high = weight * h[:, 0]
        prior = high + (1 - weight) * step.uplift(d[:, 0], reset)
        before = a.project(prior)
        like = obs[:, :, step.LABEL]
    else:
        h, d, first, mid = step.distribute473(x, ab, rates)
        high = weight * h
        before = prior = high + (1.0 - weight) * d
        like = obs
    post, z = summarize(prior, like)
    visible = a.project(post) if dense else post
    chosen = active.nonzero().flatten()
    log = x.new_zeros(len(x), 8)
    # A normalized multiplier is also sufficient for the rule and phase marginals.
    mult = like / v4(z)
    if len(chosen):
        ii = chosen
        plain = basic[ii][:, :, step.LABEL] if dense else basic[ii]
        without, b = summarize(prior[ii], plain)
        n = a.project(without) if dense else without
        p = visible[ii]
        f = cues(
            r[ii],
            p,
            n,
            a.read476(p, mask[ii], tab[ii], dense),
            a.read476(n, mask[ii], tab[ii], dense),
        )
        alpha = gate(f, w, role)
        v = v4(alpha)
        log[ii] = torch.cat([f, alpha[:, None], z[ii, None], b[:, None]], 1)
        mult = mult.index_copy(0, ii, v * mult[ii] + (1 - v) * (plain / v4(b)))
        if kind == "direct":
            post = prior * mult
        else:
            post = post.index_copy(0, ii, (1 - v) * without + v * post[ii])
        visible = a.project(post) if dense else post
    if dense:
        support = visible.sum((1, 3))
        ab = torch.where(
            support[:, None, step.LABEL, None] > 0, step.return_table(post), reset
        )
    else:
        l, b = a.lift478(reset)
        fast = (1 - weight) * d
        ab = step.details473(
            post,
            (weight * first + fast * l[:, None, :, None]) * mult,
            (weight * mid + fast * b[:, None, :, None]) * mult,
            reset,
        )
    q = (high * mult).flatten(1).sum(1)
    return (
        visible,
        ab,
        step.rates473(before, visible, sign, coef),
        0.05 + 0.9 * q,
    ), log


def path(ctx, coef, r, w, role="live", kind="internal", record=False):
    start, table, at, seq, _ = ctx
    dense = kind == "expanded"
    reset = table if dense else step.compact473(table)
    out, trace = [], []
    for t, entry in enumerate(seq):
        sign, mask, tab, obs, _basic = entry
        if t == 0:
            state, _ = a.initial476(start, table, coef, sign, obs, dense)
            log = start.new_zeros(len(start), 8)
        else:
            state, log = advance(state, reset, entry, coef, at == t, r, w, role, kind)
        out.append(a.read476(state[0], mask, tab, dense))
        if record:
            v = a.flat476(state, dense)
            assert v.min() > -1.0e-10 and v.max() < 1.0 + 1.0e-10
            assert (v[:, :40].sum(1) - 1).abs().max() < 1.0e-10
            assert (v[:, 40:49] + v[:, 49:58]).max() < 1.0 + 1.0e-10
            trace.append(torch.cat((v, log), 1))
    return torch.stack(out, 1), torch.stack(trace, 1) if record else None


def fit(batch, coef):
    data, public, y, at = batch
    prior = a.prior469(public, coef)
    ctx = a.context478(data, coef, prior, at)
    keep = torch.arange(20)[None] >= at[:, None]
    results = {}
    for name in FITS:

        def objective(w, k=name):
            pred = path(ctx, coef, prior[0][:, 0], w, k)[0]
            return ((env.cost(pred, y) * keep).sum(1) / keep.sum(1)).mean()

        results[name] = env.fit(env.init(5), objective)
    return results


def run486(data, coef, origin, at, w, role="live", kind="internal", size=20):
    return path(
        a.context478(data, coef, origin, at, size),
        coef,
        origin[0][:, 0],
        w,
        role,
        kind,
        True,
    )


def check_replay(data, coef, origin, at, records, w, result, runner):
    ids = torch.arange(len(at))
    for length in range(1, 21):
        view = step.a.prefix471(data, ids, length)
        known = torch.where(at < length, at, -1)
        short = runner(view, coef, origin, known, w, size=length)
        assert all(
            torch.equal(p[:, :length], q) for p, q in zip(result, short, strict=True)
        )
    public = [r[0] for r in records]
    clean = [step.a.flip(r[0], r[1]) for r in records]

    def replay(src):
        return runner(data, coef, a.prior469(src, coef), at, w)

    repair = replay(clean)
    for src, prior in ((public, result), (clean, repair)):
        assert all(torch.equal(p, q) for p, q in zip(replay(src), prior, strict=True))
    return repair, a.prior469(clean, coef)


def compare(data, coef, origin, at, records, core, params, fixed):
    pred = {}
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
    pred["V"] = step.compact_path473(data, coef, origin)[0]
    plain = list(data)
    plain[3] = data[7]
    pred["N"] = step.compact_path473(plain, coef, origin)[0]
    pred["threshold"] = decide485(data, coef, origin)[0][0]
    return pred


def validate(data, coef, origin, at, records, fits, pred, errors):
    w = fits["live"][0]
    p, tr = run486(data, coef, origin, at, w)
    pred["live"] = p
    for method in ("direct", "expanded"):
        q, log = run486(data, coef, origin, at, w, kind=method)
        pred["matched" if method == "direct" else method] = q
        errors.extend((a.close(q, p), a.close(log, tr)))
    for ctl, target in (("full", "V"), ("skip", "N"), ("threshold", "threshold")):
        q, log = run486(data, coef, origin, at, w, ctl)
        errors.append(a.close(q, pred[target]))
    ctx = a.context478(data, coef, origin, at)
    for k in (*FITS[1:], "inverse"):
        pred[k] = path(ctx, coef, origin[0][:, 0], fits.get(k, (w,))[0], k)[0]
    when = torch.arange(20)[None, :] - at[:, None]
    alpha = tr[torch.arange(len(at)), at, 67, None, None]
    pred["pair"] = torch.where(
        (when < 0)[:, :, None], pred["V"], alpha * pred["V"] + (1.0 - alpha) * pred["N"]
    )
    pred["answer"] = torch.where((when == 0)[:, :, None], pred["pair"], pred["V"])
    errors.extend(
        (
            a.close(pred["V"][when < 0], p[when < 0]),
            a.close(pred["pair"][when == 0], p[when == 0]),
        )
    )
    (repair, rt), clean = check_replay(
        data, coef, origin, at, records, w, (p, tr), run486
    )
    pred["repair"] = repair
    return {"trace": tr, "corrected": clean, "repair_trace": rt}


@torch.no_grad()
def study(seeds, trainer=fit, validator=validate):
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
    fits = trainer(batch, coef)
    train_at = batch[-1].tolist()
    del batch, source
    data, skip, locked, records, calls, *_ = env.acquire(first, n, coef, core, clock)
    assert torch.equal(data[7], skip[3])
    at = torch.tensor([v[0] for v in calls])
    assert at.min() >= 2 and at.max() <= 16
    origin = a.prior469([rec[0] for rec in records], coef)
    pred = compare(data, coef, origin, at, records, core, params, fixed)
    errors = []
    extras = validator(data, coef, origin, at, records, fits, pred, errors)
    for q in pred.values():
        env.rank(q)
    assert max(errors) < 1.0e-10
    gold = env.targets(locked, pred["live"])
    return as_json(
        dict(
            first=first,
            n=n,
            coef=coef,
            common=core,
            train_at=train_at,
            fitted=fits,
            clock=certificate,
            initial=origin,
            sequence=a.context478(data, coef, origin, at)[3],
            checks=calls,
            damage=[sum(bits) for _, bits, _ in records],
            errors=errors,
            predictions=pred,
            gold=gold,
            adapter_training=journal,
            **extras,
        )
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
