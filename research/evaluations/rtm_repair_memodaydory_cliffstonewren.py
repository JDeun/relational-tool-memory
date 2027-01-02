"""Let evidence choose between learned phase memory and a reversible walk."""

import json

import rtm_repair_memodaydory_willowpondswift as prev
import torch
from rtm_repair_memodaydory_willowpondswift import (
    a,
    b,
    close,
    fingerprint,
    phase,
    prior469,
    tick,
)

SEEDS = range(440301001, 440301009)
LABEL = phase.LABEL
BARS = ([1, 0, 2, 3, 4, 7, 8, 5, 6, 9], [2, 1, 0, 3, 7, 5, 9, 4, 8, 6])
MODES = ("remember", "walk", "locked", "equal", "opposite", "scrub", "uniform")


def project(x):
    return b.read_phase469(x)


def uplift(z, table):
    return z[..., LABEL, :] * table


def return_table(start, uniform=False):
    total = start.sum((1, 3), keepdim=True)
    den = project(total)[:, :, LABEL, :]
    flat = 1 / project(torch.ones_like(total))[:, :, LABEL, :]
    table = (
        flat if uniform else torch.where(den > 0, total / den.clamp_min(1.0e-100), flat)
    )
    close(project(table), torch.ones_like(den[:, :, :10, :]))
    return table


def init472(init, role, dense):
    weights, cells = init
    memory = cells * weights[:, :, None, None, None]
    start = memory.sum(1)
    table = return_table(start, role == "uniform")
    h = 1.0 if role == "remember" else 0.0 if role == "walk" else 0.5
    raw = memory if dense else start[:, None]
    return h * raw, (1 - h) * project(raw), table[:, None]


def one472(old, x, z, table, obs, sign, coef, role):
    # Keep masses joint. One likelihood normalizer for the two paths.
    x = x * obs[:, None, :, LABEL, :]
    z = z * obs[:, None]
    l = x.flatten(1).sum(1)
    r0 = z.flatten(1).sum(1)
    norm = l + r0
    assert norm.min() > 0
    x = x / norm[:, None, None, None, None]
    z = z / norm[:, None, None, None, None]
    visible = project(x.sum(1)) + z.sum(1)
    before = old.sum((1, 3))
    now = visible.sum((1, 3))
    features = torch.stack(
        (
            torch.ones_like(norm),
            now.square().sum(1),
            (now - before).abs().sum(1),
            sign[:, 0] * sign[:, 1],
        ),
        1,
    )
    rates = (features @ coef + old.new_tensor(phase.m.LOGIT)).sigmoid()
    u, v, r = rates.T
    if role == "scrub":
        x = uplift(project(x), table)
    h = b.advance_phase469(x, u, v)
    d = 0.9 * z + 0.05 * (z[:, :, :, BARS[0]] + z[:, :, :, BARS[1]])
    rr = r[:, None, None, None, None]
    h = h + rr * (h.flip(-1) - h)
    d = d + rr * (d.flip(-1) - d)
    keep = {
        "locked": 1.0,
        "remember": 1.0,
        "walk": 1.0,
        "equal": 0.5,
        "opposite": 0.05,
    }.get(role, 0.95)
    return (
        keep * h + (1 - keep) * uplift(d, table),
        keep * d + (1 - keep) * project(h),
        visible,
        torch.cat([l[:, None], r0[:, None], rates], 1),
    )


def external472(x, z, table, obs, sign, coef):
    # Retain six hypotheses. Use explicit projection and transition matrices.
    n = len(x)
    lookup = x.new_zeros(28, 10)
    lookup[torch.arange(28), LABEL] = 1

    def reduce(w):
        return (w.transpose(-1, -2) @ lookup).transpose(-1, -2)

    def visible(x, z):
        return (reduce(x) + z).sum(1)

    old = visible(x, z)
    full = x * obs[:, None, :, LABEL, :]
    walk = z * obs[:, None]
    mass = (reduce(full) + walk).sum((1, 2, 3, 4))
    p = full / mass[:, None, None, None, None]
    q = walk / mass[:, None, None, None, None]
    cur = visible(p, q)
    feat = torch.stack(
        (
            torch.ones_like(mass),
            cur.sum((1, 3)).square().sum(1),
            (cur.sum((1, 3)) - old.sum((1, 3))).abs().sum(1),
            sign[:, 0] * sign[:, 1],
        ),
        1,
    )
    rates = torch.sigmoid(feat @ coef + x.new_tensor(phase.m.LOGIT))
    u, v, r = rates.T
    m = torch.eye(28, dtype=x.dtype).repeat(n, 1, 1)
    for j, k in enumerate(phase.ACTIVE):
        m[:, j, j] -= u
        m[:, j, j + 9] += u
        m[:, j + 9, j + 9] -= v
        m[:, j + 9, k + 18] += 0.5 * v
        m[:, j + 9, phase.SECOND[j] + 18] += 0.5 * v
    w = 0.90 * torch.eye(10, dtype=x.dtype)
    for perm in BARS:
        w[torch.arange(10), perm] += 0.05

    def rotate(x, m):
        a = x.transpose(-1, -2)
        s = r[:, None, None, None, None]
        return (((1 - s) * a + s * a.flip(-2)) @ m).transpose(-1, -2)

    moved = rotate(p, m[:, None, None])
    alt = rotate(q, w)
    lifted = (alt.transpose(-1, -2) @ lookup.T).transpose(-1, -2) * table
    log = torch.cat(
        (
            full.flatten(1).sum(1, keepdim=True),
            walk.flatten(1).sum(1, keepdim=True),
            rates,
        ),
        1,
    )
    return 0.95 * moved + 0.05 * lifted, 0.95 * alt + 0.05 * reduce(moved), cur, log


def path_b472(data, coef, init, role="switch", dense=False, size=20):
    x, z, table = init472(init, role, dense)
    trace = []
    tags = []
    notes = []
    index = torch.arange(len(x))
    for t in range(size):
        sign, mask, tab, obs = tick(data, index, t)
        if dense:
            x, z, cur, log = external472(x, z, table, obs, sign, coef)
            alt = torch.where(mask[:, :, None], cur[:, 1].flip(-1), cur[:, 1])
            ans = ((cur[:, 0] + alt).flatten(1)[:, None] @ tab).squeeze(1)
        else:
            old = project(x[:, 0]) + z[:, 0]
            x, z, cur, log = one472(old, x, z, table, obs, sign, coef, role)
            ans = b.read466(cur, mask, tab)
        trace.append(ans)
        notes.append(log)
        tags.append(fingerprint(x, z, table, log, ans))
    return torch.stack(trace, 1), tags, x.sum(1), z.sum(1), torch.stack(notes, 1), table


def research_b472(data, core, public, calls, coef, pred, errors):
    info, prior_repair = prev.research472(data, core, public, calls, coef, pred, errors)
    pred["forecast_a472"] = pred.pop("switch")
    pred["forecast_check472"] = pred.pop("switch_check")
    index = torch.arange(len(calls))

    def build(records, controls):
        init = prior469(records, coef)

        def run(**kw):
            return path_b472(data, coef, init, **kw)

        path, tags, x, z, log, table = run()
        direct = run(dense=True)
        errors.extend(
            close(t, u)
            for t, u in zip(
                (path, x, z, log, table), (direct[0], *direct[2:]), strict=True
            )
        )
        if controls:
            info.update(
                method="phase_walk",
                walk_tags=tags,
                walk_log=log.tolist(),
                walk_return=table[:, 0, 0, :, 0].tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = direct[0]
            for key in MODES:
                pred[key + "_b472"] = run(role=key)[0]
            g = log[:, :, :1] / (log[:, :, :1] + log[:, :, 1:2])
            pred["out_b472"] = g * pred["remember_b472"] + (1 - g) * pred["walk_b472"]
            for key in MODES:
                close(path[:, 0], pred[key + "_b472"][:, 0])
            for size in range(1, 21):
                short = path_b472(a.prefix471(data, index, size), coef, init, size=size)
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[4], log[:, :size])
                )
        return path, tags, log

    path, tags, log = build(public, True)

    def repair(records):
        a.rank(prior_repair(records))
        clean = [a.flip(v[0], v[1]) for v in records]
        fixed, restored, values = build(clean, False)
        for src, original, expected, notes in (
            (public, path, tags, log),
            (clean, fixed, restored, values),
        ):
            replay, got, entries = build(src, False)
            assert (
                got == expected
                and torch.equal(replay, original)
                and torch.equal(entries, notes)
            )
        info["walk_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return a.study(seeds, experiment=research_b472)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
