"""Development gate for source changes. Only public observations train the two mixtures."""

import json
from copy import copy

import numpy as np
import rtm_repair_memodaydory_ashpointlark as a
import rtm_repair_memodaydory_stonebrookprinia as r
import rtm_repair_memodaydory_willowlakewren as d

SEEDS = range(246101001, 246101005)
X = np.arange(512)
FRONT = (X // 2) % 2 == 0
PILOT = (~FRONT) & (X < 128)
APPLY = ~(FRONT | PILOT)
WAVE = X // 128
GRID = a.GRID
# A slot is a public context and an input, not a latent assignment.
BACK = np.tile(a.BACK, (1, 2))
DELTA = np.arange(-2, 3)
PRIOR = np.r_[0.5, np.full(24, 0.5 / 24)]
STATES = [(4, 0, 0)] + [
    (at, slot, v) for at in (1, 2) for slot in range(6) for v in (1, -1)
]


def patterns(j):
    sig = np.tile(BACK, (25, 1, 1))
    for i, (start, slot, v) in enumerate(STATES):
        if j >= start:
            sig[i, :, slot] = v
    return sig


SIGNS = [patterns(j) for j in range(4)]


def shifted(seed, k):
    return int(a.fresh(seed - 100 * k, 77).permutation(4)[k // 2]) if k % 2 else 4


def service(job, seed, k, ctx, moving):
    # Private mechanics live only inside the service. Metadata is released to the audit last.
    h = a.assignment(seed, k, 78)
    rng = a.fresh(seed, 80)
    t = int(rng.integers(1, 3)) if moving else 4
    c = int(rng.integers(2))
    fix = bool(a.MODES[h] in (1, 2))
    s = int(a.SOURCES[h] - 1) if fix else int(rng.integers(3))
    sign = 1 if fix else -1
    active = (ctx == c) & APPLY & (WAVE >= t)
    minus = np.array(
        [
            np.zeros(512, bool),
            np.ones(512, bool),
            a.fresh(seed, 79).random(512) < 0.75,
            FRONT,
        ]
    )[a.MODES[h]]
    seen = np.zeros(512, bool)

    def ask(act):
        mask = act < 3
        assert not (seen & mask).any()
        seen[mask] = True
        y = copy(job).ask(act)
        base = minus & (act == a.SOURCES[h] - 1)
        y[np.where(active & (act == s), sign < 0, base)] *= -1
        assert np.array_equal(y != 0, mask)
        return y

    def audit():
        return t, c * 3 + s, sign, seen.copy()

    return ask, audit


def event(pos, neg, ctx, act, y):
    ix = np.flatnonzero(act < 3)
    return 3 * ctx[ix] + act[ix], a.response(pos, neg, ix, act) * y[ix, None]


class Memory:
    """Untouched likelihood and the replacement likelihood ratios for each slot."""

    def __init__(self, hist):
        self.log = hist.copy()
        self.diff = np.zeros((2, 6, 2, 5, 10))

    def write(self, j, data, scale=1):
        cells, z = data
        for slot in np.unique(cells):
            loc = z[cells == slot]
            basic = np.log1p(loc[:, :, None] * BACK[:, slot]).sum(0)
            self.log += scale * basic
            if j:
                swap = np.log1p(loc[:, None, :] * np.array([1, -1])[:, None]).sum(0)
                self.diff[: min(j, 2), slot] += scale * (swap[:, :, None] - basic)

    def mass(self):
        return a.normalize(
            self.log
            + a.prior()
            + np.log(PRIOR[:, None, None])
            + np.concatenate([np.zeros((1, 5, 10)), self.diff.reshape(24, 5, 10)])
        )[0]


def replay(hist, events):
    # Independent dense evaluation of all hypotheses from the selected observations.
    score = np.broadcast_to(hist + a.prior(), (25, 5, 10)).copy()
    for j, (cells, z) in enumerate(events):
        for cell in np.unique(cells):
            factor = 1 + z[cells == cell, None, :, None] * SIGNS[j][:, None, :, cell]
            score += np.log(factor).sum(0)
    return a.normalize(score + np.log(PRIOR[:, None, None]))[0]


def moments(p, j):
    rho = GRID @ p.sum((0, 2))
    sign = np.einsum("im,imk->k", p.sum(1), SIGNS[j])
    cross = np.einsum("irm,r,imk->k", p, GRID, SIGNS[j])
    return rho, sign, cross


def channels(pos, neg, ctx, mom):
    rho, sign, cross = mom
    key = 3 * ctx + np.arange(3)[:, None]

    def combine(x, y):
        return ((x + y) * sign[key] + (x - y) * cross[key]) * 0.5

    return pos[0] * rho, combine(pos[1], neg[1]), combine(pos[2], neg[2])


def explicit(pos, neg, ctx, p, j):
    # Expand the five transfer hypotheses first, without the cross moment.
    key = 3 * ctx + np.arange(3)[:, None]
    signed = np.einsum("irm,imk->rk", p, SIGNS[j])

    def expand(x, y):
        return sum(
            s[key] * ((1 + v) * x + (1 - v) * y) * 0.5
            for v, s in zip(GRID, signed, strict=True)
        )

    return (
        sum(v * pos[0] * m for v, m in zip(GRID, p.sum((0, 2)), strict=True)),
        expand(pos[1], neg[1]),
        expand(pos[2], neg[2]),
    )


def receipt(probs, op):
    # Before reveal, integrate over names for each possible public mode.
    mat = a.s.a.f.b.e.kernel(op, 5).sum(2)
    p = np.stack(probs, axis=1)[:, :, None]
    dist = p * mat[DELTA, 0] + (1 - p) * mat[DELTA, 1]
    np.testing.assert_allclose(dist.sum(2), 1, atol=2e-12, rtol=0)
    return dist


def direction(row, act, y):
    raw = a.direction(row, act, y)
    return raw[0] / raw.sum(0)


def forecast(prob, dist):
    return prob[:, None, None] * dist + (1 - prob[:, None, None]) * dist[:, :, ::-1]


def best(scores):
    return a.s.i.m.b.pick(scores)


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=3e-11)


def modes(base, alt, weight):
    return base + (alt - base) * weight


def calibrate(rows, which):
    out = []
    for c in (0, 1):
        num = den = 0.0
        for row in rows:
            x, z, y = row[which]
            keep = (row["ctx"] == c) & row["valid"] & APPLY
            delta = (z - x)[keep]
            num += np.sum((y - x)[keep] * delta)
            den += np.sum(delta**2)
        out.append(float(np.clip(num / den, 0, 1)) if den else 0.0)
    return np.array(out)


def measure(prob, gap):
    label = gap[:, None] == DELTA
    loss = ((prob - label) ** 2).sum(1)
    plus = prob[:, 3:].sum(1) >= prob[:, :2].sum(1) - 1e-12
    ok = plus == (gap > 0)
    return loss, plus, ok


def setup(seed, k, model, moving):
    trained, theta = model
    job = a.environment(seed, k, 256, shifted)
    w, u, probs, pos, loc = st = a.s.start(job, trained)
    neg = a.s.a.h.channel(w._replace(d=-w.d), trained[0], "memory")
    R = a.m.table(seed, k)[0]
    safe = a.fast.certificate(u, R)
    live = a.gate.decide(st, safe, *a.m.prices(seed, 256), theta) & a.t.active(
        u, job.size
    )
    ctx = (w.z.old[0] > 0).astype(int)
    ask, audit = service(job, seed, k, ctx, moving)
    op = trained[1][2]

    def score(row):
        return a.s.d.score(row, u, probs, op.kernel)

    def result():
        x = job.reveal()
        v = a.s.view(x, u, probs)
        bank = a.fast.prepare(v, op, R, safe)

        def read(weight):
            return a.fast.read(bank, weight, v, R)[0]

        return v.gap, x.x.mode.astype(int), read

    return pos, neg, loc, ctx, live, ask, audit, score, receipt(probs, op), result


def edit(mem, hist, events, j, pos, neg, ctx, score, mix):
    # Remove, replace, withdraw correction and put the original event back.
    before = mem.mass()
    cells, z = events[-1]
    if not len(cells):
        return []
    short = (cells[1:], z[1:])
    old = (cells[:1], z[:1])
    new = (old[0], -old[1])
    fixed = (cells, np.vstack([-z[:1], z[1:]]))
    audit = []
    for sign, part, expected in [
        (-1, old, short),
        (1, new, fixed),
        (-1, new, short),
        (1, old, events[-1]),
    ]:
        mem.write(j, part, sign)
        cur = mem.mass()
        ref = replay(hist, events[:-1] + [expected])
        close(cur, ref)
        row = channels(pos, neg, ctx, moments(cur, j + 1))
        other = explicit(pos, neg, ctx, ref, j + 1)
        stable = a.channels(
            pos, neg, a.distribution(mem.log, "memory"), "memory", False
        )[0]
        stable2 = a.channels(pos, neg, ref[0] / ref[0].sum(), "direct", False)[0]
        np.testing.assert_array_equal(
            best(modes(score(stable), score(row), mix)),
            best(modes(score(stable2), score(other), mix)),
        )
        audit.append(((stable, row), (stable2, other)))
    close(before, mem.mass())
    return audit


def execute(seed, k, model, moving, policy=None, check=False):
    pos, neg, loc, ctx, live, ask, audit, score, dist, finish = setup(
        seed, k, model, moving
    )
    front = np.where(live & FRONT, loc, 3)
    old = ask(front)
    hist = a.ledger(pos, neg, front, old, a.FRONT, check)[0].sum(0)
    mid = np.full(512, 3, int)
    ix = np.flatnonzero(live & PILOT)
    mid[ix] = r.coverage(a.information(pos, neg, ix, a.distribution(hist, "memory")))
    y = ask(mid)
    act = np.minimum(front, mid)
    y += old
    mem = Memory(hist)
    events = [event(pos, neg, ctx, mid, y)]
    mem.write(0, events[0])
    weight = np.zeros(2) if policy is None else policy
    mix = weight[ctx]
    names = ("base", "change", "direct", "peer", "zero", "reverse")
    prob = {n: np.full(512, 0.5) for n in names}
    sense = {n: np.full(512, 0.5) for n in names}
    random = a.fresh(seed, 81).integers(3, size=512) if policy is None else None
    trace = []
    repairs = []
    for j in range(1, 4):
        target = APPLY & (WAVE == j)
        use = live & target
        post = mem.mass()
        base = post[0] / post[0].sum()
        log = mem.log
        close(base, a.distribution(log, "memory"))
        basic = a.channels(pos, neg, base, "memory", False)[0]
        dynamic = channels(pos, neg, ctx, moments(post, j))
        tracing = [np.tile(base.sum(0) @ a.BACK, 2), moments(post, j)[1]]
        trace.append(modes(*tracing, np.repeat(weight, 3)))
        rows = {
            "base": basic,
            "change": dynamic,
            "zero": a.channels(pos, neg, a.distribution(log, "zero"), "zero", False)[0],
            "reverse": a.channels(
                pos, neg, a.distribution(log, "opposite"), "opposite", False
            )[0],
        }
        rows["direct"] = dynamic
        peer = basic
        if check:
            ref = replay(hist, events)
            close(post, ref)
            peer = a.channels(pos, neg, ref[0] / ref[0].sum(), "direct", False)[0]
            for x, z in zip(basic, peer, strict=True):
                close(x, z)
            direct = explicit(pos, neg, ctx, ref, j)
            for x, z in zip(dynamic, direct, strict=True):
                close(x, z)
            rows["direct"] = direct
        rows["peer"] = peer
        if random is None:
            raw = score(basic)
            choice = best(modes(raw, score(dynamic), mix))
            direct_choice = best(modes(score(peer), score(rows["direct"]), mix))
            np.testing.assert_array_equal(choice, direct_choice)
        else:
            choice = random
        current = np.where(use, choice, 3)
        # Freeze every selected response probability before the actual call.
        for name, row in rows.items():
            sense[name][use] = (1 + row[1][choice[use], X[use]]) * 0.5
        reply = ask(current)
        act[use] = choice[use]
        y[use] = reply[use]
        for name, row in rows.items():
            prob[name][target] = direction(row, current, reply)[target]
        events.append(event(pos, neg, ctx, current, reply))
        mem.write(j, events[-1])
        if check and j == 1:
            repairs = edit(mem, hist, events, j, pos, neg, ctx, score, mix)
    close(prob["direct"], prob["change"])
    close(sense["direct"], sense["change"])
    assert np.array_equal(live, act < 3)
    # No mode, names, public execution outcome or audit has entered these forecasts.
    frozen = {n: forecast(val, dist) for n, val in prob.items()}
    gap, mode, read = finish()
    assert np.all(abs(gap) <= 2)
    public = {n: val[X, mode] for n, val in frozen.items()}
    if policy is None:
        return {
            "ctx": ctx,
            "valid": live,
            "receipt": (public["base"], public["change"], gap[:, None] == DELTA),
            "sensor": (sense["base"], sense["change"], (1 + y) * 0.5),
        }

    def raw(q):
        return read((q, 1 - q))

    # Reuse actual inputs only, never query a response for a changed historical action.
    if repairs:
        current_mix = modes(prob["base"], prob["change"], mix)
        original = raw(current_mix)
        renewed = []
        for left, right in repairs:
            answers = []
            for basic, row in (left, right):
                candidate = current_mix.copy()
                mask = APPLY & (WAVE == 2)
                candidate[mask] = modes(
                    direction(basic, act, y), direction(row, act, y), mix
                )[mask]
                answers.append(raw(candidate))
            np.testing.assert_array_equal(*answers)
            renewed.append(answers[0])
        np.testing.assert_array_equal(renewed[0], renewed[2])
        np.testing.assert_array_equal(renewed[-1], original)

    def mixread(coef, other="change"):
        v = coef[ctx]
        base = "peer" if other == "direct" else "base"
        pred = modes(public[base], public[other], v[:, None])
        return (*measure(pred, gap), raw(modes(prob[base], prob[other], v)))

    predictions = {
        n: (*measure(public[n], gap), raw(prob[n]))
        for n in ("base", "change", "zero", "reverse")
    }
    predictions["actual"] = mixread(weight)
    predictions["direct"] = mixread(weight, "direct")
    close(predictions["direct"][0], predictions["actual"][0])
    for i in (1, 2, 3):
        np.testing.assert_array_equal(
            predictions["direct"][i], predictions["actual"][i]
        )
    post = mem.mass()
    if check:
        close(post, replay(hist, events))
    static = post[0] / post[0].sum()
    trace.append(
        modes(
            np.tile(static.sum(0) @ a.BACK, 2),
            moments(post, 3)[1],
            np.repeat(weight, 3),
        )
    )
    t, slot, sign, seen = audit()
    assert np.array_equal(seen, live)
    latency = []
    if moving:
        hit = APPLY & live & (WAVE >= t) & (3 * ctx + act == slot)
        path = sign * np.stack(trace)[:, slot]
        ok = np.flatnonzero(path[t - 1 :] > 1e-12)
        lag = int(ok[0]) if len(ok) else -1
        latency = [
            t,
            slot,
            sign,
            int(hit.sum()),
            lag,
            int((hit & (WAVE < t + lag)).sum()) if lag >= 0 else -1,
            int(path[-1] > 1e-12),
        ]
    return {
        "act": act,
        "y": y,
        "gap": gap,
        "pred": predictions,
        "mix": mixread,
        "lag": latency,
        "edits": int(bool(repairs)),
        "checks": int(live.sum()),
        "ctx": ctx,
    }


def masks(gap):
    valid = APPLY & (gap != 0)
    return valid, valid[::2], valid[1::2], valid[::2] & valid[1::2]


def compare(ref, z, mask):
    _, x, y, both = mask

    def bits(vec):
        return [vec[::2] & x, vec[1::2] & y, vec[::2] & vec[1::2] & both]

    b = bits(z[2])
    r0 = bits(ref[2])
    n = lambda a0: int(a0.sum())
    return [
        round(float(z[0][APPLY].sum()) * 1e12),
        *[n(t) for t in b],
        n((ref[1] != z[1]) & mask[0]),
        n((ref[3] != z[3]) & APPLY),
        *[n(l & ~r0i) for l, r0i in zip(r0, b, strict=True)],
        *[n(r0i & ~l) for l, r0i in zip(r0, b, strict=True)],
    ]


def validation(seed, k, model, moving, b, h):
    controls = {
        "memory": b,
        "sensor": h,
        "stationary": np.zeros(2),
        "transition": np.ones(2),
    }
    reports = {n: execute(seed, k, model, moving, c, True) for n, c in controls.items()}
    main = reports["memory"]
    mask = masks(main["gap"])
    pred = {n: r0["pred"]["actual"] for n, r0 in reports.items()}
    for src in reports.values():
        np.testing.assert_array_equal(main["gap"], src["gap"])
        np.testing.assert_array_equal(main["act"] < 3, src["act"] < 3)
        keep = main["act"] == src["act"]
        np.testing.assert_array_equal(main["y"][keep], src["y"][keep])
    pred.update(
        direct=main["pred"]["direct"],
        action=main["pred"]["base"],
        full=main["pred"]["change"],
        zero=main["pred"]["zero"],
        opposite=main["pred"]["reverse"],
        fixedSensor=main["mix"](h),
        output=reports["stationary"]["mix"](b),
    )
    scores = {n: compare(pred["memory"], t, mask) for n, t in pred.items()}
    assert scores["memory"][1:] == scores["direct"][1:]
    loss_a = pred["memory"][0][APPLY]
    loss_b = pred["direct"][0][APPLY]
    close(loss_a, loss_b)
    error = float(np.max(np.abs(loss_a - loss_b)))
    assert abs(float(loss_a.sum() - loss_b.sum())) < 1e-9
    return {
        "k": k,
        "moving": moving,
        "error": error,
        "checks": main["checks"],
        "eligible": [int(t.sum()) for t in mask[1:]],
        "scores": scores,
        "edits": sum(z["edits"] for z in reports.values()),
        "lag": {n: z["lag"] for n, z in reports.items()},
        "choice": {n: int((z["act"] != main["act"]).sum()) for n, z in reports.items()},
    }


def fit(seed):
    trained = d.fit_shared(seed)
    return [(trained, d.fit_one(seed + 100 * k, k, trained)[1]) for k in range(8)]


def batch(seed):
    models = fit(seed)
    rows = [
        execute(seed + offset + 100 * k, k, m, offset >= 70)
        for offset in (60, 65, 70, 75)
        for k, m in enumerate(models)
    ]
    b = calibrate(rows, "receipt")
    h = calibrate(rows, "sensor")
    checks = [
        validation(seed + offset + 100 * k, k, m, offset == 85, b, h)
        for offset in (80, 85)
        for k, m in enumerate(models)
    ]
    return {
        "receipt": b.tolist(),
        "sensor": h.tolist(),
        "train": sum(int((row["valid"] & APPLY).sum()) for row in rows),
        "checks": checks,
    }


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
