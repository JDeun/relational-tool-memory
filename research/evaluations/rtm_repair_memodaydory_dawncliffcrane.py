"""Learn separate flip evidence after movement and after staying."""

import json

import rtm_repair_memodaydory_grovepeakmyna as prev
import rtm_repair_memodaydory_mossbankavocet as a
import torch
from rtm_repair_memodaydory_mossbankavocet import (
    close,
    dense478,
    fingerprint,
    flat476,
    initial476,
    network478,
    rates478,
    read476,
    routes478,
    safe477,
    sparse478,
    step,
)

SEEDS = range(452501001, 452501009)


def conditional478(p, r, delta, role):
    x, y = delta.chunk(2, 1)
    if role == "tied":
        x = y = (1 - p) * x + p * y
    if role == "center":
        diff = 0.5 * (y - x)
        x, y = -p * diff, (1 - p) * diff
    if role == "swap":
        x, y = y, x
    h = torch.minimum(r, 1 - r)
    first, second = r + h * x, r + h * y
    return (1 - p) * first + p * second, p * (1 - p) * (second - first)


def observe478(raw, p, r, c):
    rate = torch.cat(rates478(p, r, c), 1)
    left = torch.cat((raw[:, :, 0], raw[:, :, 2]), 1)
    right = torch.cat((raw[:, :, 1], raw[:, :, 3]), 1)
    mass = (1 - rate) * left + rate * right
    norm = mass.sum(1)
    assert norm.min() > 0
    weight = mass / norm[:, None]
    return norm, weight, weight * (right - left) / safe477(right + left)


def path_c478(context, coef, w, role="live", record=False, borrow=None):
    start, reset, at, seq, dense = context
    tab0 = reset if dense else step.compact473(reset)
    blank = start.new_zeros(len(at), 10)
    empty = start.new_zeros(len(at), 20)
    mem = (empty,) * 4
    out, tags, notes, scores = [], [], [], []
    advance = dense478 if dense else sparse478
    last = None
    for t, (sign, mask, tab, obs, basic) in enumerate(seq):
        if role == "noverify":
            obs = basic
        start_mem = (at >= 0) & (t >= at)
        use = (at >= 0) & (t > at)
        if t == 0:
            state, z = initial476(start, reset, coef, sign, obs, dense)
            pred = state[0]
            delta = empty
            c = p = r = blank
        else:
            x, phase, rates, g = last
            prep = routes478(step.compact473(phase) if dense else phase, rates, g)
            p, r = prep[-2:]
            delta = network478(mem, torch.cat((1 - p, p), 1), w)
            if role == "shared":
                delta = torch.cat(
                    [
                        (x.sum((1, 3)) * d).sum(1, keepdim=True).expand_as(p)
                        for d in delta.chunk(2, 1)
                    ],
                    1,
                )
            if role == "reverse":
                delta = -delta
            if role == "roll":
                delta = torch.cat([d.roll(1, 1) for d in delta.chunk(2, 1)], 1)
            if role == "zero":
                delta = 0.0 * delta
            if borrow is not None:
                delta = borrow[:, t]
            delta = torch.where(use[:, None], delta, 0.0)
            mean, c = conditional478(p, r, delta, role)
            state, z, raw = advance(last, tab0, coef, sign, obs, (*prep[:-1], mean), c)
            pred = state[0]
            if role in ("held", "open", "cut"):
                state, z, raw = advance(last, tab0, coef, sign, obs, prep, blank)
                if role == "cut":
                    pred = torch.where(
                        (at + 1 == t)[:, None, None, None], pred, state[0]
                    )
                mean, c = r, blank
            r = mean
            norm, weight, value = observe478(raw, p, r, c)
            if record:
                close(norm, z)
                close(weight.sum(1), torch.ones_like(z))
                r0, r1 = rates478(p, r, c)
                close((1 - p) * r0 + p * r1, r)
                assert (
                    min(r0.min(), r1.min()) >= -1.0e-12
                    and max(r0.max(), r1.max()) <= 1.0 + 1.0e-12
                )
            fade = 0.0 if role == "last" else 0.85
            update = (mem[0] * fade + value, mem[1] * fade + weight, value, weight)
            write = (start_mem & (at == t)) if role == "freeze" else start_mem
            mem = tuple(
                torch.where(write[:, None], a, b)
                for a, b in zip(update, mem, strict=True)
            )
        last = state
        scores.append(delta)
        ans = read476(pred, mask, tab, dense)
        out.append(ans)
        if record:
            close(state[0].flatten(1).sum(1), torch.ones_like(z))
            note = torch.cat(
                (flat476(state, dense), *mem, p, r, delta, c, z[:, None]), 1
            )
            notes.append(note)
            tags.append(fingerprint(note, ans, reset, start_mem))
    return (
        torch.stack(out, 1),
        tags,
        torch.stack(notes, 1) if record else None,
        torch.stack(scores, 1),
    )


FITS = (*a.FITS, "center", "tied")
ROLES = (*a.ROLES, "center", "tied", "swap")


def fit_c478(batch, coef):
    return prev.fit_b478(batch, coef), *a.train478(batch, coef, FITS, path_c478)


def research_c478(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_b478(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["contrast478"] = pred.pop("switch")
    pred["contrast_check478"] = pred.pop("switch_check")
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
        "split",
        "c478",
        ROLES,
        path_c478,
    )


def study(seeds):
    return a.run_study475(seeds, research_c478, fit_c478)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
