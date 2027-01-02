"""Pool and individualize evidence using a single predictive trust state."""

import json

import rtm_repair_memodaydory_cragriverfinch as prev
import torch
from rtm_repair_memodaydory_braepondwren import compact479
from rtm_repair_memodaydory_suncoveoriole import (
    a,
    close,
    dense479,
    evidence479,
    scale479,
    sparse479,
    step,
)

SEEDS = range(456101001, 456101009)


def options480(p, delta, x):
    average = (delta * x.sum((1, 3))).sum(1, keepdim=True)
    return scale479(p, average), scale479(p, delta)


def mix480(options, belief, role):
    common, local = options
    if role == "own":
        return local
    if role == "shared":
        return common
    return tuple(c + belief * (l - c) for c, l in zip(common, local, strict=True))


def mass480(raw, opt):
    return raw[:, :, 0] * opt[0] + raw[:, :, 1] * opt[1]


def posterior480(prior, zc, zl, role):
    if role == "recent":
        prior = torch.full_like(prior, 0.5)
    if role == "swap":
        zc, zl = zl, zc
    if role == "half":
        return torch.full_like(prior, 0.5)
    return 0.05 + 0.9 * prior * zl / ((1 - prior) * zc + prior * zl)


def update480(raw, options, belief, role):
    zc, zl = (mass480(raw, opt).sum(1, keepdim=True) for opt in options)
    return posterior480(belief, zc, zl, role)


def path480(
    context,
    coef,
    w,
    role="live",
    record=False,
    borrow=None,
    *,
    n=1,
    options=options480,
    update=update480,
):
    start, reset, at, seq, dense = context
    tab0 = reset if dense else step.compact473(reset)
    blank = start.new_zeros(len(at), 10)
    one = torch.ones_like(blank)
    mem = (blank,) * 2
    belief = start.new_full((len(at), n), 0.5)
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
            local = compact479(mem, p, w, role)
            if role == "roll":
                local = local.roll(1, 1)
            if role == "reverse":
                local = -local
            if role == "zero":
                local = blank
            local = torch.where(use[:, None], local, 0.0)
            opts = options(p, local, x)
            q0, q1 = mix480(opts, belief, role)
            delta = torch.log(q1 / q0)
            if borrow is not None:
                delta = borrow[:, t]
                q0, q1 = scale479(p, delta)
            shifted = p * q1
            args = last, tab0, coef, sign, obs, prep
            state, z, raw = advance(*args, q0, q1)
            pred = state[0]
            if role in ("held", "open", "cut", "pastonly"):
                ref, size, other = advance(*args, one, one)
                if role == "pastonly":
                    pred = ref[0]
                else:
                    state, z, raw = ref, size, other
                    if role == "cut":
                        pred = torch.where(
                            (at + 1 == t)[:, None, None, None], pred, state[0]
                        )
                    q0 = q1 = one
            norm, weight, value = evidence479(raw, p, q0, q1)
            if record:
                close(norm, z)
                close(weight.sum(1), torch.ones_like(z))
                close(q0 * (1 - p) + q1 * p, one)
                assert (value.abs() <= weight + 1.0e-12).all()
                assert (belief >= 0.05 - 1.0e-12).all() and (
                    belief <= 0.95 + 1.0e-12
                ).all()
            fade = 0.0 if role == "last" else 0.85
            pair = (mem[0] * fade + value, mem[1] * fade + weight)
            write = (start_mem & (at == t)) if role == "freeze" else start_mem
            mem = tuple(
                torch.where(write[:, None], u, v)
                for u, v in zip(pair, mem, strict=True)
            )
            if role != "freeze":
                belief = torch.where(
                    use[:, None], update(raw, opts, belief, role), belief
                )
        last = state
        scores.append(delta)
        ans = a.read476(pred, mask, tab, dense)
        out.append(ans)
        if record:
            close(state[0].flatten(1).sum(1), torch.ones_like(z))
            note = torch.cat(
                (a.flat476(state, dense), *mem, belief, p, delta, shifted, z[:, None]),
                1,
            )
            notes.append(note)
            tags.append(a.fingerprint(note, ans, reset, start_mem))
    return (
        torch.stack(out, 1),
        tags,
        torch.stack(notes, 1) if record else None,
        torch.stack(scores, 1),
    )


FITS = ("live", "open", "half", "swap", "recent")
ROLES = (
    "held",
    "open",
    "half",
    "swap",
    "recent",
    "own",
    "shared",
    "last",
    "freeze",
    "reverse",
    "roll",
    "noverify",
    "cut",
    "zero",
    "pastonly",
)


def fit_a480(batch, coef):
    return prev.fit_c479(batch, coef), *a.train478(batch, coef, FITS, path480)


def research_a480(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_c479(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["arrival479"] = pred.pop("switch")
    pred["arrival_check479"] = pred.pop("switch_check")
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
        "sharing",
        "a480",
        ROLES,
        path480,
    )


def study(seeds):
    return a.run_study475(seeds, research_a480, fit_a480)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
