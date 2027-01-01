"""Carry two conditional phase masses per nontrivial wire between reads."""

import json

import rtm_repair_memodaydory_cedarfallsibis as prev
import torch
from rtm_repair_memodaydory_cedarfallsibis import (
    BARS,
    LABEL,
    a,
    b,
    close,
    fingerprint,
    phase,
    prior469,
    project,
    return_table,
    tick,
    uplift,
)

SEEDS = range(442101001, 442101009)
G, S = BARS
K = phase.ACTIVE.tolist()
FIRST = phase.FIRST.tolist()
MODES = ("fixed", "reverse", "remember", "walk", "static", "terminal")


def rates473(before, now, sign, coef):
    x = before.sum((1, 3))
    t = now.sum((1, 3))
    features = torch.stack(
        (
            torch.ones_like(t[:, 0]),
            t.square().sum(1),
            (t - x).abs().sum(1),
            sign[:, 0] * sign[:, 1],
        ),
        1,
    )
    return (features @ coef + t.new_tensor(phase.m.LOGIT)).sigmoid()


def compact473(table):
    # Both rows in wire order. Middle positions are indexed by original wire.
    return torch.stack(
        (table[:, 0, :9, 0], table[:, 0, 9:18, 0][:, [K.index(h) for h in FIRST]]), 1
    )


def details473(total, first, mid, fallback):
    den = total.sum((1, 3))[:, K]
    val = torch.stack([v.sum((1, 3))[:, K] for v in (first, mid)], 1)
    z = den[:, None]
    return torch.where(z > 0, val / torch.where(z > 0, z, 1.0), fallback)


def bit473(x, r):
    t = r[:, None, None, None]
    return x + t * (x.flip(-1) - x)


def distribute473(x, ab, rates):
    u, v, r = rates.T
    prior = bit473(x, r)
    w = x.new_zeros(len(x), 2, 10)
    w[:, :, K] = ab
    alpha, beta = w.unbind(1)
    m = prior * (alpha * u[:, None])[:, None, :, None]
    n = prior * (beta * v[:, None])[:, None, :, None]
    stage = prior - m - n + (m + 0.5 * n)[:, :, G] + 0.5 * n[:, :, [G[j] for j in S]]
    short = 0.9 * prior + 0.05 * (prior[:, :, G] + prior[:, :, S])
    first = alpha[:, None, :, None] * prior - m
    mid = beta[:, None, :, None] * prior - n + m[:, :, G]
    return stage, short, first, mid


def observe473(x, ab, reset, rates, g, obs):
    h, d, left, right = distribute473(x, ab, rates)
    w = g[:, None, None, None]
    before = w * h + (1 - w) * d
    weighted = before * obs
    z = weighted.flatten(1).sum(1)
    assert z.min() > 0
    post = weighted / z[:, None, None, None]
    uu = x.new_zeros(len(x), 2, 10)
    uu[:, :, K] = reset
    first = (w * left + (1 - w) * d * uu[:, 0, None, :, None]) * obs
    mid = (w * right + (1 - w) * d * uu[:, 1, None, :, None]) * obs
    ab = details473(weighted, first, mid, reset)
    return before, post, ab, (h * obs).flatten(1).sum(1), (d * obs).flatten(1).sum(1), z


def compact_path473(data, coef, init, role="memory", size=20):
    weights, slices = init
    start = (slices * weights[:, :, None, None, None]).sum(1)
    reset = compact473(return_table(start))
    if role == "terminal":
        reset.zero_()
    g = start.new_full(
        (len(start),), 1.0 if role == "remember" else 0.0 if role == "walk" else 0.5
    )
    ids = torch.arange(len(g))
    tags, notes, out = [], [], []
    post = ab = rates = None
    for t in range(size):
        sign, mask, tab, obs = tick(data, ids, t)
        if t == 0:
            before = project(start)
            joint = start * obs[:, :, LABEL]
            z = hi = lo = joint.flatten(1).sum(1)
            post = project(joint) / z[:, None, None, None]
            # Obtain the two phase marginals at the first observation.
            total = joint.sum((1, 3))
            den = project(joint).sum((1, 3))[:, None, K]
            take = torch.stack(
                (total[:, :9], total[:, 9:18][:, [K.index(k) for k in FIRST]]), 1
            )
            ab = torch.where(den > 0, take / torch.where(den > 0, den, 1.0), reset)
        else:
            before, post, ab, hi, lo, z = observe473(post, ab, reset, rates, g, obs)
        if role == "static":
            ab = reset
        assert ab.min() >= -1.0e-10 and ab.sum(1).max() <= 1.0 + 1.0e-10
        rates = rates473(before, post, sign, coef)
        pred = b.read466(post, mask, tab)
        close(g * hi + (1 - g) * lo, z)
        notes.append(
            torch.cat((g[:, None], hi[:, None], lo[:, None], rates, ab.flatten(1)), 1)
        )
        if t and role not in ("fixed", "remember", "walk"):
            q = g * hi / z
            g = 0.05 + 0.9 * (1 - q if role == "reverse" else q)
        out.append(pred)
        tags.append(fingerprint(post, ab, reset, rates, g, pred))
    return torch.stack(out, 1), tags, post, torch.stack(notes, 1), g, reset


def external473(data, coef, init):
    weights, slices = init
    joint = slices * weights[:, :, None, None, None]
    table = return_table(joint.sum(1))
    g = joint.new_full((len(joint),), 0.5)
    notes, out = [], []
    future = None
    ids = torch.arange(len(g))
    for t in range(20):
        sign, mask, tab, obs = tick(data, ids, t)
        like = obs[:, :, LABEL]
        if t:
            h, d = future
            r = uplift(d, table[:, None])
        else:
            h = r = joint
        hi = (h * like[:, None]).flatten(1).sum(1)
        lo = (r * like[:, None]).flatten(1).sum(1)
        w = g[:, None, None, None, None]
        before = w * h + (1 - w) * r
        weighted = before * like[:, None]
        mass = weighted.flatten(1).sum(1)
        post = weighted / mass[:, None, None, None, None]
        whole = post.sum(1)
        q = return_table(whole)
        den = project(whole).sum((1, 3))
        q = torch.where(den[:, None, LABEL, None] > 0, q, table)
        projected = uplift(project(post), q[:, None])
        close(project(projected), project(post))
        close(projected.sum((1, 2, 4)), whole.sum((1, 3)))
        rates = b.rates469(before.sum(1), whole, sign, coef)
        future = prev.dense_move472(projected, rates)
        visible = project(projected).sum(1)
        other = torch.where(mask[:, :, None], visible[:, 1].flip(-1), visible[:, 1])
        out.append(((visible[:, 0] + other).flatten(1)[:, None] @ tab).squeeze(1))
        notes.append(
            torch.cat(
                (g[:, None], hi[:, None], lo[:, None], rates, compact473(q).flatten(1)),
                1,
            )
        )
        if t:
            g = 0.05 + 0.9 * g * hi / mass
    return torch.stack(out, 1), visible, torch.stack(notes, 1), g, compact473(table)


def research473(data, core, public, calls, coef, pred, errors):
    info, previous = prev.research_c472(data, core, public, calls, coef, pred, errors)
    pred["merge472"] = pred.pop("switch")
    pred["merge_check472"] = pred.pop("switch_check")
    ids = torch.arange(len(calls))

    def build(records, controls):
        init = prior469(records, coef)
        path, tags, x, log, g, reset = compact_path473(data, coef, init)
        reference = external473(data, coef, init)
        errors.extend(
            close(r, s)
            for r, s in zip((path, x, log, g, reset), reference, strict=True)
        )
        if controls:
            info.update(
                method="conditional",
                conditional_tags=tags,
                conditional_log=log.tolist(),
                conditional_end=g.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = reference[0]
            for key in MODES:
                pred[key + "_a473"] = compact_path473(data, coef, init, role=key)[0]
            close(pred["static_a473"], pred["scrub_c472"])
            close(pred["walk_a473"], pred["walk_b472"])
            trust = log[:, :, :1] * log[:, :, 1:2]
            trust = trust / (trust + (1 - log[:, :, :1]) * log[:, :, 2:3])
            pred["output_a473"] = (
                trust * pred["remember_a473"] + (1 - trust) * pred["walk_a473"]
            )
            for size in range(1, 21):
                short = compact_path473(
                    a.prefix471(data, ids, size), coef, init, size=size
                )
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[3], log[:, :size])
                )
        return path, tags, log

    path, tags, log = build(public, True)

    def repair(records):
        a.rank(previous(records))
        clean = [a.flip(x[0], x[1]) for x in records]
        fixed, restored, notes = build(clean, False)
        for src, original, expected, values in (
            (public, path, tags, log),
            (clean, fixed, restored, notes),
        ):
            replay, got, entries = build(src, False)
            assert (
                expected == got
                and torch.equal(original, replay)
                and torch.equal(values, entries)
            )
        info["conditional_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return a.study(seeds, experiment=research473)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
