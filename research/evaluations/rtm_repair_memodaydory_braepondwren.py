"""Keep two decayed statistics instead of a separate most recent observation."""

import json

import rtm_repair_memodaydory_suncoveoriole as prev
import torch
from rtm_repair_memodaydory_suncoveoriole import (
    a,
    close,
    dense479,
    evidence479,
    safe477,
    scale479,
    sparse479,
    step,
)

SEEDS = range(454301001, 454301009)


def features479(mem, p, role):
    total, count = mem
    norm = count.sum(1, keepdim=True)
    recent = total / safe477(count + 0.02 * norm)
    if role == "bare":
        recent = torch.zeros_like(recent)
    age = norm.expand_as(count) if role == "duration" else count
    return torch.stack((total / (count + 0.02), age / (1 + age), recent, p), 2)


def compact479(mem, p, w, role):
    f = features479(mem, p, role)
    ref = f * f.new_tensor([0.0, 1.0, 0.0, 1.0])
    a = w[:40].reshape(4, 10)

    def layer(v):
        return (v @ a + w[40:50]).tanh()

    d = ((layer(f) - layer(ref)) @ w[50:]).tanh()
    return d * 4 if role == "wide" else d


def path_b479(
    context,
    coef,
    w,
    role="live",
    record=False,
    borrow=None,
    policy=compact479,
    evidence=evidence479,
):
    start, reset, at, seq, dense = context
    tab0 = reset if dense else step.compact473(reset)
    blank = start.new_zeros(len(at), 10)
    one = torch.ones_like(blank)
    mem = (blank,) * 2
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
            update = (mem[0] * fade + value, mem[1] * fade + weight)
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


FITS = (*prev.FITS, "bare", "duration")
ROLES = (*prev.ROLES, "bare", "duration")


def fit_b479(batch, coef):
    return prev.fit_a479(batch, coef), *a.train478(batch, coef, FITS, path_b479)


def research_b479(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_a479(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["motion479"] = pred.pop("switch")
    pred["motion_check479"] = pred.pop("switch_check")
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
        "compact",
        "b479",
        ROLES,
        path_b479,
    )


def study(seeds):
    return a.run_study475(seeds, research_b479, fit_b479)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
