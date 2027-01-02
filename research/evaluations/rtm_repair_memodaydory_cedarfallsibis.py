"""Keep one joint phase state and defer the two predictions until the next read."""

import json

import rtm_repair_memodaydory_cliffstonewren as prev
import torch
from rtm_repair_memodaydory_cliffstonewren import (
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

SEEDS = range(440501001, 440501009)
MODES = ("fixed", "reverse", "remember", "walk", "scrub", "uniform", "terminal")


def move_c472(last, rates, table, role):
    # last is a posterior. A linear move of it takes place before
    # the current observation, using only the recorded rates.
    u, v, r = rates.T
    wire = project(last)
    if role == "scrub":
        last = uplift(wire, table)
    h = b.advance_phase469(last, u, v)
    d = 0.90 * wire + 0.05 * (wire[:, :, BARS[0]] + wire[:, :, BARS[1]])
    rr = r[:, None, None, None]
    return h + rr * (h.flip(-1) - h), d + rr * (d.flip(-1) - d)


def prior_c472(m, rate, cond, g, role):
    h, d = move_c472(m, rate, cond, role)
    weight = g[:, None, None, None]
    return h * weight + (1 - weight) * uplift(d, cond), project(h), d


def dense_move472(state, rates):
    # Apply a shared kernel to six weighted histories. Keep both forecasts.
    u, v, r = rates.T
    trans = state
    rev = project(state)
    bit = r[:, None, None, None, None]
    x = (1 - bit) * trans + bit * trans.flip(-1)
    y = (1 - bit) * rev + bit * rev.flip(-1)
    h = x.clone()
    for k, w in enumerate(phase.ACTIVE):
        a = x[:, :, :, k] * u[:, None, None, None]
        b0 = x[:, :, :, 9 + k] * v[:, None, None, None]
        h[:, :, :, k] -= a
        h[:, :, :, 9 + k] += a - b0
        h[:, :, :, w + 18] += 0.5 * b0
        h[:, :, :, phase.SECOND[k] + 18] += 0.5 * b0
    d = 0.90 * y
    for ix in BARS:
        for j, k in enumerate(ix):
            d[:, :, :, k] += 0.05 * y[:, :, :, j]
    return h, d


def path_c472(data, coef, init, role="switch", dense=False, size=20):
    weights, cells = init
    joint = cells * weights[:, :, None, None, None]
    m = joint.sum(1)
    cond = return_table(m, role == "uniform")
    if role == "terminal":
        cond = torch.zeros_like(cond)
        cond[:, :, 18:] = 1.0
    g = m.new_full(
        (len(m),), 1.0 if role == "remember" else 0.0 if role == "walk" else 0.5
    )
    index = torch.arange(len(m))
    tags = []
    diary = []
    ans = []
    pending = None
    rates = None
    for t in range(size):
        sign, mask, tab, obs = tick(data, index, t)
        like = obs[:, :, LABEL, :]
        if dense:
            if t == 0:
                # No lift or latent movement at the first read.
                x = y = joint * like[:, None]
                wire = project(joint).sum(1)
            else:
                assert pending is not None
                h, d = pending
                x = h * like[:, None]
                y = uplift(d * obs[:, None], cond[:, None])
                w = g[:, None, None, None]
                wire = w * project(h).sum(1) + (1 - w) * d.sum(1)
            a0 = x.flatten(1).sum(1)
            b0 = y.flatten(1).sum(1)
            w = g[:, None, None, None, None]
            posterior = w * x + (1 - w) * y
            z = posterior.flatten(1).sum(1)
            posterior = posterior / z[:, None, None, None, None]
            m = posterior.sum(1)
            visible = project(posterior).sum(1)
            before = wire.sum((1, 3))
            now = visible.sum((1, 3))
            feat = torch.stack(
                [
                    torch.ones_like(g),
                    now.square().sum(1),
                    (now - before).abs().sum(1),
                    sign[:, 0] * sign[:, 1],
                ],
                1,
            )
            rates = (feat @ coef + m.new_tensor(phase.m.LOGIT)).sigmoid()
            pending = dense_move472(posterior, rates)
            alt = torch.where(mask[:, :, None], visible[:, 1].flip(-1), visible[:, 1])
            pred = ((visible[:, 0] + alt).flatten(1)[:, None] @ tab).squeeze(1)
        else:
            if t == 0:
                prior = m
                a0 = b0 = (prior * like).flatten(1).sum(1)
            else:
                assert rates is not None
                prior, h0, d0 = prior_c472(m, rates, cond, g, role)
                a0 = (h0 * obs).flatten(1).sum(1)
                b0 = (d0 * obs).flatten(1).sum(1)
            new = prior * like
            z = new.flatten(1).sum(1)
            m = new / z[:, None, None, None]
            rates = b.rates469(prior, m, sign, coef)
            pred = b.read466(project(m), mask, tab)
        assert z.min() > 0
        close(g * a0 + (1 - g) * b0, z)
        ans.append(pred)
        diary.append(torch.cat([g[:, None], a0[:, None], b0[:, None], rates], 1))
        if t and role not in ("fixed", "remember", "walk"):
            trust = g * a0 / z
            if role == "reverse":
                trust = 1 - trust
            g = 0.05 + 0.90 * trust
        tags.append(fingerprint(m, cond, rates, g, pred))
    return torch.stack(ans, 1), tags, m, torch.stack(diary, 1), g, cond


def research_c472(data, core, public, calls, coef, pred, errors):
    info, prior_repair = prev.research_b472(
        data, core, public, calls, coef, pred, errors
    )
    pred["phase_b472"] = pred.pop("switch")
    pred["phase_check472"] = pred.pop("switch_check")
    index = torch.arange(len(calls))

    def build(records, controls):
        init = prior469(records, coef)

        def run(**kw):
            return path_c472(data, coef, init, **kw)

        path, tags, m, log, g, table = run()
        direct = run(dense=True)
        errors.extend(
            close(t, u)
            for t, u in zip(
                (path, m, log, g, table), (direct[0], *direct[2:]), strict=True
            )
        )
        if controls:
            info.update(
                method="merged",
                merge_tags=tags,
                merge_log=log.tolist(),
                merge_last=g.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = direct[0]
            for key in MODES:
                pred[key + "_c472"] = run(role=key)[0]
            for key in ("walk", "remember"):
                close(pred[key + "_c472"], pred[key + "_b472"])
            mix = log[:, :, :1]
            trust = mix * log[:, :, 1:2]
            trust = trust / (trust + (1 - mix) * log[:, :, 2:3])
            pred["out_c472"] = (
                trust * pred["remember_b472"] + (1 - trust) * pred["walk_b472"]
            )
            for key in MODES:
                end = 2 if key in ("fixed", "reverse", "uniform", "terminal") else 1
                close(path[:, :end], pred[key + "_c472"][:, :end])
            close(path[:, :2], pred["phase_b472"][:, :2])
            for size in range(1, 21):
                short = path_c472(a.prefix471(data, index, size), coef, init, size=size)
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[3], log[:, :size])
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
        info["merge_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return a.study(seeds, experiment=research_c472)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
