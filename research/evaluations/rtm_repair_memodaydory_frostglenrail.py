"""A one-step association between the latent transition rule and bit change.

The decision is made at T+1, before reading the T+2 observation. Two
implementations push both probability and signed provenance through it.
"""

import json

import rtm_repair_memodaydory_berrycrestlark as old
import rtm_repair_memodaydory_dappledgroveauk as signed
import rtm_repair_memodaydory_foxtailmeadowauk as env
import rtm_repair_memodaydory_heathridgefinch as pair
import rtm_repair_memodaydory_maplewindhawk as stage
import rtm_repair_memodaydory_mossbankavocet as a
import rtm_repair_memodaydory_orchardhillkite as pooled
import torch
from rtm_repair_memodaydory_ochrepeakmurre import unfold481

step = a.step
SEEDS = range(466301001, 466301009)
FITS = ("live", "none", "score", "tag", "open", "pure")
CONTROLS = ("none", "score", "tag", "open", "pure", "flip", "even", "noverify", "prior")
HISTORY = {
    "normalized483": old.path_b483,
    "within484": pair.path_a484,
    "classes484": pooled.path_b484,
    "paired484": signed.path_c484,
}


def ratio(x, y):
    return x / torch.where(y > 0, y, 1.0)


def v4(q):
    return q[:, None, None, None]


def joint(g, r):
    return torch.stack((g * (1 - r), g * r, (1 - g) * (1 - r), (1 - g) * r), 1)


def radius(g, r, tau):
    return v4(0.9 * joint(g, r).amin(1)) * tau


def early(x, h, score, role):
    s = (8 * h).tanh()
    if role == "none":
        return torch.zeros_like(x)
    if role == "score":
        return score
    if role == "tag":
        return s
    if role == "flip":
        return -s * score
    if role == "even":
        return s * score * torch.where(torch.arange(10) % 2 == 0, -1.0, 1.0)[:, None]
    return s * score


def compact(last, h, reset, obs, tau, law):
    x, ab, rates, g = last
    # Apply the signed difference on sources before the two wire maps.
    shift = law(g, rates[:, 2], tau)
    zero = rates * torch.tensor([1.0, 1.0, 0.0])

    def move(m):
        bit = step.bit473(m, rates[:, 2])
        delta = m * shift
        high = v4(g) * bit + delta - delta.flip(-1)
        low = (1.0 - v4(g)) * bit - delta + delta.flip(-1)
        hi, _, first, mid = step.distribute473(high, ab, zero)
        fast = 0.9 * low + 0.05 * (low[:, :, a.G] + low[:, :, a.S])
        return hi + fast, hi, first, mid, fast

    before, hi, first, mid, fast = move(x)
    token = move(x * h)[0]
    l, r = a.lift478(reset)
    mass = before * obs
    phase = step.details473(
        mass,
        (first + fast * l[:, None, :, None]) * obs,
        (mid + fast * r[:, None, :, None]) * obs,
        reset,
    )
    return before, phase, token, hi


def external(last, h, reset, obs, tau, law):
    # Explicit four-cell law, full 28-stage transport, no compact phase update.
    x, table, rates, g = last
    r = rates[:, 2]
    d = law(g, r, tau)
    aa, ab, ba, bb = map(v4, joint(g, r).unbind(1))
    left, right, low, high = aa + d, ab - d, ba - d, bb + d
    assert min(q.min() for q in (left, right, low, high)) >= -1.0e-12
    for q, p in (
        (left + right, v4(g)),
        (low + high, 1.0 - v4(g)),
        (right + high, v4(r)),
        (left + low, 1.0 - v4(r)),
    ):
        assert (q - p).abs().max() < 1.0e-12

    def inputs(m):
        return (m * left + (m * right).flip(-1), m * low + (m * high).flip(-1))

    stacked = torch.stack((*inputs(x), *inputs(x * h)), 1)
    still = rates.clone()
    still[:, 2] = 0.0
    hi, lo = step.prev.dense_move472(step.uplift(stacked, table[:, None]), still)
    before = hi[:, 0] + step.uplift(lo[:, 1], reset)
    mass = before * obs[:, :, step.LABEL]
    support = a.project(mass).sum((1, 3))
    phase = torch.where(
        support[:, None, step.LABEL, None] > 0, step.return_table(mass), reset
    )
    return a.project(before), phase, a.project(hi[:, 2]) + lo[:, 3], a.project(hi[:, 0])


def advance(last, h, reset, obs, tau, coef, sign, dense, law):
    before, phase, amount, hi = (external if dense else compact)(
        last, h, reset, obs, tau, law
    )
    mass = before * obs
    z = mass.flatten(1).sum(1)
    assert z.min() > 0.0
    post = mass / v4(z)
    weight = (hi * obs).flatten(1).sum(1) / z
    state = post, phase, step.rates473(before, post, sign, coef), 0.05 + 0.9 * weight
    return state, ratio(amount * obs, mass), z, before


def path(context, coef, w, role="live", record=False, *, decide=early, law=radius):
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
            state, h, z, before = advance(
                state, h, reset, obs, tau, coef, sign, dense, law
            )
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
        tau = torch.where(v4((at >= 0) & (t == at + 1)), decide(x, h, score, role), 0.0)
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
        base = path(context, coef, w, "none", False, decide=decide, law=law)[0]
        val = torch.where(
            (torch.arange(len(seq))[None, :] == at[:, None] + 2)[:, :, None], val, base
        )
    return val, pre, trace


def effect(context, trace, p0, p1, law):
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
    (_left, _mid, _m, weights), _, _, _ = a.routes478(ab, rates, g)
    change = weights - weights.new_tensor([0.9, 0.05, 0.0, 0.05])
    cross = (change[:, None, :, :, None] * f[:, :, a.DEST]).sum(3)
    D = (torch.stack((cross, -cross), 3) * x[..., None]).reshape(len(x), 40, 4)
    unit = law(g, rates[:, 2], torch.ones_like(x))
    bottom = law(g, rates[:, 2], -torch.ones_like(x))
    d = law(g, rates[:, 2], tau).flatten(1)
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


def as_json(x):
    if hasattr(x, "tolist"):
        return as_json(x.tolist())
    if isinstance(x, dict):
        return {k: as_json(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [as_json(v) for v in x]
    return x


def fit_paths(batch, coef, roles, runner, history):
    data, records, y, at = batch
    ctx = a.context478(data, coef, a.prior469(records, coef), at)
    keep = torch.arange(20)[None, :] > at[:, None]
    results = {}
    for k in (*roles, *history):

        def objective(w, key=k):
            q = (
                history[key](ctx, coef, w)[0]
                if key in history
                else runner(ctx, coef, w, key)[0]
            )
            return ((env.cost(q, y) * keep).sum(1) / keep.sum(1)).mean()

        results[k] = env.fit(env.init(60), objective)
    return results


@torch.no_grad()
def study(
    seeds, runner=path, law=radius, roles=FITS, controls=CONTROLS, history=HISTORY
):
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
    probe = effect(ctx, trace, point, pre[ids, at + 2], law)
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
