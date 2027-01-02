"""Let experience hypotheses assign different speeds at fixed mean motion."""

import json

import rtm_repair_memodaydory_sandwillowcrane as last
import torch
from rtm_repair_memodaydory_silvermapleauk import (
    calibrate474,
    close,
    cost,
    distribution,
    features474,
    fingerprint,
    fit,
    full_update474,
    init,
    prev,
    prior469,
    project,
    rank,
    step,
    tick,
)

SEEDS = range(444501001, 444501009)
CONTROLS = ("still", "inverse", "erase", "start", "no_check", "short", "phase")
K = step.K


def speed474(raw, rates, m, role):
    nu = raw.flatten(2).sum(2)
    avg = (nu * m).sum(1, keepdim=True)
    cap = 1 - rates[:, :2].amax(1, keepdim=True).clamp_min(0.1)
    s = (m - avg) / 2
    if role == "inverse":
        s = -s
    if role == "still":
        s = torch.zeros_like(s)
    if role == "shared":
        s = avg.expand_as(m)
    return s, 1 + cap * s


def tilts474(rates, rho, role):
    _n, h = rho.shape
    rates = rates.repeat_interleave(h, 0)
    a, b, c = rates.unbind(1)
    f = rho.flatten()
    if role != "short":
        a, b = a * f, b * f
    if role == "phase":
        f = torch.ones_like(f)
    return torch.stack((a, b, c), 1), f[:, None, None, None]


def mix474(raw, ab, rates, g, speed, role):
    rr, f = tilts474(rates, speed, role)
    src = raw.flatten(0, 1)
    hi, lo, left, mid = step.distribute473(
        src, ab.repeat_interleave(raw.size(1), 0), rr
    )
    stationary = step.bit473(src, rr[:, 2])
    low = stationary + f * (lo - stationary)
    w = g[:, None, None, None, None]
    before = w * hi.view_as(raw) + (1 - w) * low.view_as(raw)
    return (
        before,
        hi.view_as(raw).sum(1),
        low.view_as(raw).sum(1),
        left.view_as(raw).sum(1),
        mid.view_as(raw).sum(1),
    )


def direct474(raw, table, reset, rates, g, rho):
    # Explicit transitions on the 28 phases, once per interpretation.
    n, h = raw.shape[:2]
    joint = step.uplift(raw, table[:, None])
    expanded = rates[:, None, :].expand(-1, h, -1)
    r = torch.cat((expanded[:, :, :2] * rho[:, :, None], expanded[:, :, 2:]), 2)
    hi, _ = step.prev.dense_move472(
        joint.reshape(n * h, 1, 2, 28, 2), r.reshape(n * h, 3)
    )
    hi = hi.reshape_as(joint)
    p = rates[:, 2, None, None, None, None]
    x = (1 - p) * raw + p * raw.flip(-1)
    b = 0.05 * rho[:, :, None, None, None]
    d = (1 - 2 * b) * x + b * (x[:, :, :, step.G] + x[:, :, :, step.S])
    w = g[:, None, None, None, None]
    return w * hi + (1 - w) * step.uplift(d, reset[:, None]), hi


def covariance474(raw, ab, rates, g, s, actual):
    pooled = raw.sum(1, keepdim=True)
    signed = (raw * s[:, :, None, None, None]).sum(1, keepdim=True)
    unit = torch.ones_like(s[:, :1])
    fixed = mix474(pooled, ab, rates, g, unit, "live")[0][:, 0]
    step1 = mix474(signed, ab, rates, g, unit, "live")[0][:, 0]
    stay = mix474(signed, ab, rates, g, 0 * unit, "live")[0][:, 0]
    gap = (1 - rates[:, :2].amax(1).clamp_min(0.1))[:, None, None, None]
    close(fixed + gap * (step1 - stay), actual.sum(1))
    close(signed.flatten(1).sum(1), torch.zeros_like(g))


def path_c474(
    data, coef, origin, w, role="live", size=20, dense=False, record=False, patch=None
):
    first, slices = origin
    severity = first.new_tensor([0.0, 1.0, 0.25, 0.25, 0.25, 0.25]).expand_as(first)
    idx = torch.arange(len(first))
    initial = slices * first[:, :, None, None, None]
    reset = step.return_table(initial.sum(1))
    base = step.compact473(reset)
    alpha, beta = prev.expand473(base).unbind(1)
    old = first
    m = verified = zero = torch.zeros_like(first)
    g = first.new_full((len(first),), 0.5)
    states, notes, tags, out = [], [], [], []
    raw = rates = ab = table = pred = before = post = None
    for t in range(size):
        sign, mask, tab, obs = tick(data, idx, t)
        basic = data[7][idx, t]
        if t == 0:
            speed = torch.ones_like(m)
            joint = initial
            hi = None
            cov = torch.zeros_like(g)
        else:
            if patch is not None:
                raw, ab, rates, g, _ = patch[1][t - 1]
                m = patch[0][t - 1][-1]
            if role == "erase":
                raw = raw.flatten(2).sum(2)[:, :, None, None, None] * raw.sum(
                    1, keepdim=True
                )
            s, speed = speed474(raw, rates, m, role)
            cov = (raw * s[:, :, None, None, None]).sum(1).flatten(1).abs().sum(1)
            if record:
                if role != "shared":
                    close((raw.flatten(2).sum(2) * speed).sum(1), torch.ones_like(g))
                assert speed.min() > 0.0 and speed.max() <= 2.0
            if dense:
                joint, hi = direct474(raw, table, reset, rates, g, speed)
            else:
                pred, h, low, left, mid = mix474(raw, ab, rates, g, speed, role)
                if record and role == "live":
                    covariance474(raw, ab, rates, g, s, pred)
                before = pred.sum(1)
                weighted = before * obs
                z = weighted.flatten(1).sum(1)
                post = weighted / z[:, None, None, None]
                gg = g[:, None, None, None]
                x = gg * left + (1 - gg) * low * alpha[:, None, :, None]
                y = gg * mid + (1 - gg) * low * beta[:, None, :, None]
                ab = step.details473(weighted, x * obs, y * obs, base)
                g = 0.05 + 0.9 * g * (h * obs).flatten(1).sum(1) / z
        if dense or t == 0:
            pred = project(joint)
            before, post, table, g = full_update474(joint, hi, reset, obs, zero, g)
            ab = step.compact473(table)
        raw = last.a.measure474(pred, obs)
        now = raw.flatten(2).sum(2)
        public = distribution((pred * basic[:, None]).flatten(2).sum(2))
        verified = verified + (now - public)
        rates = step.rates473(before, post, sign, coef)
        f = features474(
            now, first, old, zero if role == "no_check" else verified, severity
        )
        if role == "start":
            f = features474(first, first, first, zero, severity)
        m = 0.5 * calibrate474(f, w)
        old = now
        if dense:
            ans = last.a.read474(raw, mask, tab).sum(1)
        else:
            ans = step.b.read466(post, mask, tab)
        out.append(ans)
        if record:
            close(post, raw.sum(1))
            states.append((raw, ab, rates, g, m))
            notes.append(
                torch.cat(
                    (
                        now,
                        public,
                        verified,
                        m,
                        speed,
                        rates,
                        g[:, None],
                        ab.flatten(1),
                        cov[:, None],
                    ),
                    1,
                )
            )
            tags.append(fingerprint(raw, ab, base, rates, g, verified, m, ans))
    return torch.stack(out, 1), tags, torch.stack(notes, 1) if record else None, states


def fit_c474(batch, coef):
    data, records, y = batch
    origin = prior469(records, coef)
    fitted = {}
    diary = {}
    for role in ("live", "start", "shared"):

        def objective(w, mode=role):
            return cost(path_c474(data, coef, origin, w, mode)[0], y).mean()

        fitted[role], diary[role] = fit(init(60), objective)
    return last.fit_b474(batch, coef), fitted, diary


def research_c474(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary = trained
    info, previous = last.research_b474(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["single474"] = pred.pop("switch")
    pred["single_check474"] = pred.pop("switch_check")
    w = fitted["live"]
    ids = torch.arange(len(calls))

    def build(records, controls):
        origin = prior469(records, coef)

        def run(role="live", **kwargs):
            return path_c474(data, coef, origin, w, role, **kwargs)

        path, tags, log, states = run(record=True)
        ref, _, dense, checks = run(dense=True, record=True)
        errors.extend((close(path, ref), close(log, dense)))
        for l, r in zip(states, checks, strict=True):
            errors.extend(close(x, y) for x, y in zip(l, r, strict=True))
        if controls:
            info.update(
                method="speed",
                speed_log=log.tolist(),
                speed_tags=tags,
                speed_weights={key: v.tolist() for key, v in fitted.items()},
                speed_training=diary,
            )
            pred["switch"] = path
            pred["switch_check"] = ref
            still = run("still", record=True)
            for role in CONTROLS:
                pred[role + "_c474"] = still[0] if role == "still" else run(role)[0]
            pred["output_c474"] = run(patch=(states, still[3]))[0]
            pred["initial_c474"] = path_c474(
                data, coef, origin, fitted["start"], "start"
            )[0]
            pred["shared_c474"] = path_c474(
                data, coef, origin, fitted["shared"], "shared"
            )[0]
            for k in ("still_c474", "erase_c474"):
                errors.append(close(pred[k], pred["conditional473"]))
            errors.append(close(path[:, :2], pred["output_c474"][:, :2]))
            for size in range(1, 21):
                short = path_c474(
                    step.a.prefix471(data, ids, size),
                    coef,
                    origin,
                    w,
                    size=size,
                    record=True,
                )
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[2], log[:, :size])
                )
        return path, tags, log

    path, tags, log = build(public, True)

    def repair(records):
        rank(previous(records))
        clean = [step.a.flip(x[0], x[1]) for x in records]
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
        info["speed_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return prev.run_study473(seeds, research_c474, fit_c474)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
