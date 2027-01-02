"""Carry the origin of verification evidence through posterior wire transitions."""

import json

import rtm_repair_memodaydory_sagepinerobin as prev
import torch
from rtm_repair_memodaydory_cragriverfinch import (
    DEST,
    a,
    close,
    dense_c479,
    safe477,
    sparse_c479,
    step,
)

SEEDS = range(458101001, 458101009)


def contrast481(x, u):
    return (x - u) / safe477(x + u)


def wires481(x):
    return x.sum((1, 3))


def carry481(tag, flow, x, last, obs, prep, z, dense):
    joint = tag[:, :, None] * flow
    if dense:
        amount = joint.sum(1)
    else:
        idx = DEST.flatten().expand(len(tag), -1)
        amount = torch.zeros_like(tag).scatter_add(1, idx, joint.flatten(1))
    return amount / safe477(wires481(x))


def extend481(tag, x):
    return tag[:, None, :, None].expand_as(x)


def score481(x, h, mask, tab, dense, w, role):
    def total(t):
        return t.flatten(1).sum(1)

    b = total(x * h)
    dev = h - b[:, None, None, None]
    var = total(x * dev.square())
    p = a.read476(x, mask, tab, dense)
    c = a.read476(x * dev, mask, tab, dense)
    f = torch.stack((b, var, p.square().sum(1), (p * c).sum(1)), 1)
    if role == "blind":
        f = f * f.new_tensor([1.0, 1.0, 0.0, 0.0])
    hidden = (f @ w[:40].reshape(4, 10) + w[40:50]).tanh()
    eta = 0.45 * (hidden @ w[50:]).tanh()
    return eta, dev, f, c


def path481(
    context,
    coef,
    w,
    role="live",
    record=False,
    borrow=None,
    *,
    width=10,
    reducer=wires481,
    carry=carry481,
    expand=extend481,
    score=score481,
):
    start, reset, at, seq, dense = context
    tab0 = reset if dense else step.compact473(reset)
    one = start.new_ones(len(at), 10)
    tag = start.new_zeros(len(at), width)
    out, tags, notes, scores = [], [], [], []
    advance = dense_c479 if dense else sparse_c479
    last = None
    for t, (sign, mask, tab, obs, basic) in enumerate(seq):
        if role == "noverify":
            obs = basic
        active = (at >= 0) & (t >= at)
        use = (at >= 0) & (t > at)
        if t == 0:
            state, z = a.initial476(start, reset, coef, sign, obs, dense)
        else:
            _, phase, rates, g = last
            prep = a.routes478(step.compact473(phase) if dense else phase, rates, g)
            state, z, _, flow = advance(last, tab0, coef, sign, obs, prep, one, one)
            if role != "static":
                h = carry(tag, flow, state[0], last, obs, prep, z, dense)
                tag = torch.where(use[:, None], h, tag)
            if (at == t).any():
                base = advance(last, tab0, coef, sign, basic, prep, one, one)[0]
                h = contrast481(reducer(state[0]), reducer(base[0]))
                if role == "flip":
                    h = -h
                if role == "roll":
                    h = h.reshape(len(at), -1, 10).roll(1, 2).reshape_as(h)
                if role == "zero":
                    h = torch.zeros_like(h)
                tag = torch.where((at == t)[:, None], h, tag)
        x = state[0]
        eta, dev, features, cov = score(x, expand(tag, x), mask, tab, dense, w, role)
        if role == "reverse":
            eta = -eta
        if role == "skipfirst":
            use = use & (t != at + 1)
        if role == "pulse":
            use = use & (t == at + 1)
        eta = torch.where(use, eta, 0.0)
        factor = 1 + eta[:, None, None, None] * dev
        if borrow is not None:
            factor = borrow[:, t]
        pred = x * factor
        if borrow is not None:
            pred = pred / pred.sum((1, 2, 3), keepdim=True)
        if role not in ("held", "open", "cut"):
            state = (pred, *state[1:])
            if role == "pastonly":
                pred = x
        elif role == "cut":
            pred = torch.where((at + 1 == t)[:, None, None, None], pred, x)
        last = state
        scores.append(factor)
        ans = a.read476(pred, mask, tab, dense)
        out.append(ans)
        if record:
            assert (tag.abs() <= 1.0 + 1.0e-10).all()
            assert (factor >= 0.1 - 1.0e-10).all() and (factor <= 1.9 + 1.0e-10).all()
            close(state[0].flatten(1).sum(1), torch.ones_like(z))
            close(ans, a.read476(x, mask, tab, dense) + eta[:, None] * cov)
            note = torch.cat(
                (a.flat476(state, dense), tag, features, eta[:, None], z[:, None]), 1
            )
            notes.append(note)
            tags.append(a.fingerprint(note, ans, reset, active))
    return (
        torch.stack(out, 1),
        tags,
        torch.stack(notes, 1) if record else None,
        torch.stack(scores, 1),
    )


FITS = ("live", "open", "static", "blind")
ROLES = (
    "held",
    "open",
    "static",
    "blind",
    "flip",
    "reverse",
    "roll",
    "noverify",
    "cut",
    "zero",
    "pastonly",
    "skipfirst",
    "pulse",
)


def fit_a481(batch, coef):
    return prev.fit_c480(batch, coef), *a.train478(batch, coef, FITS, path481)


def research_a481(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_c480(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["opposed480"] = pred.pop("switch")
    pred["opposed_check480"] = pred.pop("switch_check")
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
        "provenance",
        "a481",
        ROLES,
        path481,
    )


def study(seeds):
    return a.run_study475(seeds, research_a481, fit_a481)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
