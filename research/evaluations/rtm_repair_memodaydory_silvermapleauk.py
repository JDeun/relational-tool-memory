"""Revise the interpretation of past evidence before the next prediction."""

import json

import rtm_repair_memodaydory_westbrookdove as prev
import torch
from rtm_repair_memodaydory_westbrookdove import (
    close,
    cost,
    fingerprint,
    fit,
    init,
    prior469,
    project,
    rank,
    step,
    tick,
)

SEEDS = range(444101001, 444101009)
MODES = ("zero", "reverse", "no_check", "erase", "start")
EPS = 1.0e-8


def distribution(x):
    return x / x.sum(1, keepdim=True)


def combine(raw, delta):
    mass = (raw * delta.exp()[:, :, None, None, None]).sum(1)
    return mass / mass.flatten(1).sum(1)[:, None, None, None]


def features474(now, first, old, verified, severity):
    return torch.stack(
        (
            now,
            first,
            now - first,
            now - old,
            ((now + EPS) / (first + EPS)).log(),
            ((now + EPS) / (old + EPS)).log(),
            severity,
            verified,
        ),
        -1,
    )


def calibrate474(f, w):
    block = w.view(6, 10)
    hidden = (f @ block[:, :8].T + block[:, 8]).tanh()
    return 2 * (hidden @ block[:, 9]).tanh()


def measure474(mass, obs):
    joint = mass * obs[:, None]
    den = joint.flatten(1).sum(1)
    return joint / den[:, None, None, None, None]


def read474(post, mask, tab):
    bits = torch.where(mask[:, None, :, None], post[:, :, 1].flip(-1), post[:, :, 1])
    return (post[:, :, 0] + bits).flatten(2) @ tab


def move474(raw, ab, rates, g):
    _n, h = raw.shape[:2]
    aa = ab.repeat_interleave(h, 0)
    rr = rates.repeat_interleave(h, 0)
    a, b, *_ = step.distribute473(raw.flatten(0, 1), aa, rr)
    prob = g.repeat_interleave(h, 0)[:, None, None, None]
    return (prob * a + (1 - prob) * b).view_as(raw)


def expanded474(last, table, reset, rates, g):
    # Keep all 28 phases separately for each history during transport.
    joint = step.uplift(last, table[:, None])
    hi, lo = step.prev.dense_move472(joint, rates)
    lo = step.uplift(lo, reset[:, None])
    p = g[:, None, None, None, None]
    return p * hi + (1 - p) * lo, hi


def full_update474(joint, hi, reset, obs, delta, g):
    w = delta.exp()[:, :, None, None, None]
    whole = (joint * w).sum(1)
    before = whole / whole.flatten(1).sum(1)[:, None, None, None]
    weighted = whole * obs[:, :, step.LABEL]
    mass = weighted.flatten(1).sum(1)
    post = weighted / mass[:, None, None, None]
    table = step.return_table(post)
    valid = project(post).sum((1, 3))
    table = torch.where(valid[:, None, step.LABEL, None] > 0, table, reset)
    if hi is not None:
        signal = ((hi * w).sum(1) * obs[:, :, step.LABEL]).flatten(1).sum(1)
        g = 0.05 + 0.9 * g * signal / mass
    return project(before), project(post), table, g


def path474(
    data,
    coef,
    origin,
    w,
    role="live",
    size=20,
    dense=False,
    record=False,
    severity=None,
    policy=None,
):
    first, slices = origin
    if severity is None:
        severity = first.new_tensor([0.0, 1.0, 0.25, 0.25, 0.25, 0.25]).expand_as(first)
    joint = slices * first[:, :, None, None, None]
    reset = step.return_table(joint.sum(1))
    compact = step.compact473(reset)
    g = first.new_full((len(first),), 0.5)
    old = first
    delta = verified = torch.zeros_like(first)
    raw = table = ab = rates = None
    idx = torch.arange(len(first))
    answers, notes, tags, components = [], [], [], []
    for t in range(size):
        sign, mask, tab, obs = tick(data, idx, t)
        basic = data[7][idx, t]
        if t == 0:
            pred = project(joint)
            before, post, table, g = full_update474(joint, None, reset, obs, delta, g)
            ab = step.compact473(table)
        elif dense:
            joint, hi = expanded474(raw, table, reset, rates, g)
            pred = project(joint)
            before, post, table, g = full_update474(joint, hi, reset, obs, delta, g)
            ab = step.compact473(table)
        else:
            pred = move474(raw, ab, rates, g)
            mixed = combine(raw, delta)
            before, post, ab, high, _, z = step.observe473(
                mixed, ab, compact, rates, g, obs
            )
            g = 0.05 + 0.90 * g * high / z
        raw = measure474(pred, obs)
        now = raw.flatten(2).sum(2)
        public = distribution((pred * basic[:, None]).flatten(2).sum(2))
        verified = verified + (now - public)
        rates = step.rates473(before, post, sign, coef)
        if dense:
            comp = read474(raw, mask, tab)
            ans = (delta.exp()[:, None] @ comp).squeeze(1)
            ans = distribution(ans)
        else:
            ans = step.b.read466(post, mask, tab)
        answers.append(ans)
        f = features474(now, first, old, verified, severity)
        if role == "start":
            f = features474(first, first, first, torch.zeros_like(first), severity)
        if role == "no_check":
            f = features474(now, first, old, torch.zeros_like(first), severity)
        if record:
            close(combine(raw, delta), post)
            components.append(read474(raw, mask, tab))
        if policy is None:
            delta = calibrate474(f, w)
        else:
            delta = policy(f, w, t)
        if role == "zero":
            delta = torch.zeros_like(delta)
        if role == "reverse":
            delta = -delta
        if role == "erase":
            raw = now[:, :, None, None, None] * raw.sum(1, keepdim=True)
        adjusted = distribution(delta.exp() * now)
        if record:
            assert float(delta.abs().max()) <= 2 and now.min() >= 0
            notes.append(
                torch.cat(
                    (
                        now,
                        public,
                        verified,
                        delta,
                        adjusted,
                        rates,
                        g[:, None],
                        ab.flatten(1),
                    ),
                    1,
                )
            )
            tags.append(
                fingerprint(raw, post, ab, compact, rates, g, verified, delta, ans)
            )
        old = now
    return (
        torch.stack(answers, 1),
        tags,
        torch.stack(notes, 1) if record else None,
        torch.stack(components, 1) if record else None,
    )


def output474(trace, nominal):
    h = nominal.size(2)
    delta = trace[:, :, 3 * h : 4 * h]
    previous = torch.cat((torch.zeros_like(delta[:, :1]), delta[:, :-1]), dim=1)
    pred = (previous.exp()[:, :, None] @ nominal).squeeze(2)
    return pred / pred.sum(-1, keepdim=True)


def learn474(data, origin, y, coef, roles, **kwargs):
    fitted = {}
    diary = {}
    for role in roles:

        def objective(w, mode=role):
            return cost(path474(data, coef, origin, w, mode, **kwargs)[0], y).mean()

        fitted[role], diary[role] = fit(init(60), objective)
    return fitted, diary


def fit_a474(batch, coef):
    data, records, y = batch
    fitted, diary = learn474(data, prior469(records, coef), y, coef, ("live", "start"))
    return prev.fit_c473(batch, coef), fitted, diary


def research_a474(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary = trained
    info, previous = prev.research_c473(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["transfer473"] = pred.pop("switch")
    pred["transfer_check473"] = pred.pop("switch_check")
    w = fitted["live"]
    ids = torch.arange(len(calls))

    def build(records, controls):
        initial = prior469(records, coef)

        def run(role="live", **kwargs):
            return path474(data, coef, initial, w, role, **kwargs)

        path, tags, log, parts = run(record=True)
        ref, _, dense, components = run(dense=True, record=True)
        errors.extend((close(path, ref), close(log, dense), close(parts, components)))
        if controls:
            info.update(
                method="retrospect",
                past_log=log.tolist(),
                past_tags=tags,
                past_weights={key: v.tolist() for key, v in fitted.items()},
                past_training=diary,
            )
            pred["switch"] = path
            pred["switch_check"] = ref
            zero = run("zero", record=True)
            info["past_nominal"] = zero[2][:, :, :6].tolist()
            for role in MODES:
                pred[role + "_a474"] = zero[0] if role == "zero" else run(role)[0]
            pred["static_a474"] = path474(
                data, coef, initial, fitted["start"], "start"
            )[0]
            pred["output_a474"] = output474(log, zero[3])
            for k in ("zero_a474", "erase_a474"):
                errors.append(close(pred[k], pred["conditional473"]))
            for k in MODES + ("static", "output"):
                errors.append(close(path[:, 0], pred[k + "_a474"][:, 0]))
            errors.append(close(path[:, :2], pred["output_a474"][:, :2]))
            for size in range(1, 21):
                short = path474(
                    step.a.prefix471(data, ids, size),
                    coef,
                    initial,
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
        info["past_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return prev.run_study473(seeds, research_a474, fit_a474)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
