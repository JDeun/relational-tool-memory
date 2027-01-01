"""Learn odds of an actual change of wire from the evidence for moving versus staying."""

import json

import rtm_repair_memodaydory_dawncliffcrane as prev
import rtm_repair_memodaydory_mossbankavocet as a
import torch
from rtm_repair_memodaydory_mossbankavocet import (
    DEST,
    INV,
    LEAVE,
    G,
    S,
    close,
    lift478,
    project,
    safe477,
    step,
)

SEEDS = range(454101001, 454101009)


def scale479(p, delta):
    gain = delta.exp()
    z = 1 + p * (gain - 1)
    return 1 / z, gain / z


def evidence479(raw, p, q0, q1):
    u, v = raw.unbind(2)
    mass = q0 * u + q1 * v
    z = mass.sum(1)
    w = mass / z[:, None]
    x, y = p * u, (1 - p) * v
    signal = torch.where((p > 0) & (p < 1), w * (y - x) / safe477(y + x), 0.0)
    return z, w, signal


def sparse479(last, reset, coef, sign, obs, prep, q0, q1):
    x, _, _, g = last
    (left, mid, m, h), weights, _, r = prep
    bit = x + r[:, None, :, None] * (x.flip(-1) - x)
    factor = torch.where(LEAVE, q1[..., None], q0[..., None])
    routed = bit[:, :, :, None] * factor[:, None, :, :, None]
    here, via, _, fast = routed.unbind(3)
    by_phase = routed * h[:, None, :, :, None]
    stage = by_phase[:, :, :, 0] + by_phase[:, :, G, 1] + by_phase[:, :, INV, 2]
    short = 0.9 * here + 0.05 * (via[:, :, G] + fast[:, :, S])
    first = here * left[:, None, :, None]
    second = here * mid[:, None, :, None] + (via * m[:, None, :, None])[:, :, G]
    mix = g[:, None, None, None]
    before = mix * stage + (1 - mix) * short
    weighted = before * obs
    z = weighted.flatten(1).sum(1)
    post = weighted / z[:, None, None, None]
    ra, rb = lift478(reset)
    u = (mix * first + (1 - mix) * short * ra[:, None, :, None]) * obs
    v = (mix * second + (1 - mix) * short * rb[:, None, :, None]) * obs
    phase = step.details473(weighted, u, v, reset)
    signal = (stage * obs).flatten(1).sum(1)
    state = (
        post,
        phase,
        step.rates473(before, post, sign, coef),
        0.05 + 0.9 * g * signal / z,
    )
    raw = (bit[:, :, :, None] * obs[:, :, DEST]).sum((1, 4)) * weights
    return state, z, torch.stack([(raw * mask).sum(2) for mask in (~LEAVE, LEAVE)], 2)


def dense479(last, reset, coef, sign, obs, prep, q0, q1):
    x, table, rates, g = last
    _, _, p, _ = prep
    separate = x[:, None] * torch.eye(10, dtype=x.dtype)[None, :, None, :, None]
    # Enumerate source and destination phases and use the original bit transition.
    h, d = step.prev.dense_move472(step.uplift(separate, table[:, None]), rates)
    mix = g[:, None, None, None, None]
    base = mix * h + (1 - mix) * step.uplift(d, reset[:, None])
    moved = torch.arange(10)[:, None] != torch.as_tensor(step.LABEL)[None]
    like = obs[:, :, step.LABEL]
    joint0 = base * like[:, None]
    raw = torch.stack(
        [
            (joint0 * mask[None, :, None, :, None]).sum((2, 3, 4))
            for mask in (~moved, moved)
        ],
        2,
    )
    weight = torch.where(moved, q1[..., None], q0[..., None])[:, :, None, :, None]
    full = base * weight
    close(full.sum((2, 3, 4)), x.sum((1, 3)))
    close((full * moved[None, :, None, :, None]).sum((2, 3, 4)), x.sum((1, 3)) * p * q1)
    prior = full.sum(1)
    joint = prior * like
    z = joint.flatten(1).sum(1)
    post = project(joint) / z[:, None, None, None]
    phase = torch.where(
        post.sum((1, 3))[:, None, step.LABEL, None] > 0, step.return_table(joint), reset
    )
    signal = ((h * weight).sum(1) * like).flatten(1).sum(1)
    state = (
        post,
        phase,
        step.rates473(project(prior), post, sign, coef),
        0.05 + 0.9 * g * signal / z,
    )
    return state, z, raw


def score479(mem, p, w, role):
    return a.network478(mem, p, w) * (4 if role == "wide" else 1)


def path479(
    context,
    coef,
    w,
    role="live",
    record=False,
    borrow=None,
    policy=score479,
    evidence=evidence479,
):
    start, reset, at, seq, dense = context
    tab0 = reset if dense else step.compact473(reset)
    blank = start.new_zeros(len(at), 10)
    one = torch.ones_like(blank)
    mem = (blank,) * 4
    out, tags, notes, scores = [], [], [], []
    advance = dense479 if dense else sparse479
    last = None
    for t, (sign, mask, tab, obs, basic) in enumerate(seq):
        if role == "noverify":
            obs = basic
        start_mem = (at >= 0) & (t >= at)
        use = (at >= 0) & (t > at)
        if t == 0:
            state, z = a.initial476(start, reset, coef, sign, obs, dense)
            pred = state[0]
            delta = p = shifted = blank
        else:
            x, phase, rates, g = last
            prep = a.routes478(step.compact473(phase) if dense else phase, rates, g)
            p = prep[2]
            delta = policy(mem, p, w, role)
            if role == "shared":
                delta = (x.sum((1, 3)) * delta).sum(1, keepdim=True).expand_as(p)
            if role == "reverse":
                delta = -delta
            if role == "roll":
                delta = delta.roll(1, 1)
            if role == "zero":
                delta = blank
            if borrow is not None:
                delta = borrow[:, t]
            delta = torch.where(use[:, None], delta, 0.0)
            q0, q1 = scale479(p, delta)
            shifted = p * q1
            args = last, tab0, coef, sign, obs, prep
            state, z, raw = advance(*args, q0, q1)
            pred = state[0]
            if role in ("held", "open", "cut", "pastonly", "trust"):
                ref, size, other = advance(*args, one, one)
                if role == "pastonly":
                    pred = ref[0]
                elif role == "trust":
                    state = (*state[:3], ref[3])
                else:
                    state, z, raw = ref, size, other
                    if role == "cut":
                        pred = torch.where(
                            (at + 1 == t)[:, None, None, None], pred, state[0]
                        )
                    q0 = q1 = one
            norm, weight, value = evidence(raw, p, q0, q1)
            if record:
                close(norm, z)
                close(weight.sum(1), torch.ones_like(z))
                close(q0 * (1 - p) + q1 * p, one)
                assert (value.abs() <= weight + 1.0e-12).all()
            fade = 0.0 if role == "last" else 0.85
            update = (mem[0] * fade + value, mem[1] * fade + weight, value, weight)
            write = (start_mem & (at == t)) if role == "freeze" else start_mem
            mem = tuple(
                torch.where(write[:, None], u, v)
                for u, v in zip(update, mem, strict=True)
            )
        last = state
        scores.append(delta)
        ans = a.read476(pred, mask, tab, dense)
        out.append(ans)
        if record:
            close(state[0].flatten(1).sum(1), torch.ones_like(z))
            note = torch.cat(
                (a.flat476(state, dense), *mem, p, delta, shifted, z[:, None]), 1
            )
            notes.append(note)
            tags.append(a.fingerprint(note, ans, reset, start_mem))
    return (
        torch.stack(out, 1),
        tags,
        torch.stack(notes, 1) if record else None,
        torch.stack(scores, 1),
    )


FITS = (*a.FITS, "wide", "trust")
ROLES = (*a.ROLES, "pastonly", "wide", "trust")


def fit_a479(batch, coef):
    return prev.fit_c478(batch, coef), *a.train478(batch, coef, FITS, path479)


def research_a479(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_c478(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["split478"] = pred.pop("switch")
    pred["split_check478"] = pred.pop("switch_check")
    return a.experiment478(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        params,
        "motion",
        "a479",
        ROLES,
        path479,
    )


def study(seeds):
    return a.run_study475(seeds, research_a479, fit_a479)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
