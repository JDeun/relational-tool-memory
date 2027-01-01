"""Maintain per-wire belief marginals without enumerating the joint belief bank."""

import json

import rtm_repair_memodaydory_foamcreeklark as prev
import torch
from rtm_repair_memodaydory_foamcreeklark import a

SEEDS = range(456301001, 456301009)


def marginals480(c, l, prior):
    z = (c + prior * (l - c)).sum(1, keepdim=True)
    return prior + prior * (1 - prior) * (l - c) / z


def update_b480(raw, opts, belief, role):
    if role == "pool":
        return prev.update480(raw, opts, belief[:, :1], role).expand_as(belief)
    if role == "half":
        return torch.full_like(belief, 0.5)
    c, l = (prev.mass480(raw, x) for x in opts)
    if role == "swap":
        c, l = l, c
    if role == "recent":
        belief = torch.full_like(belief, 0.5)
    post = marginals480(c, l, belief)
    trust = 0.05 + 0.9 * post
    return trust.roll(1, 1) if role == "rotate" else trust


def path_b480(context, coef, w, role="live", record=False, borrow=None):
    return prev.path480(
        context, coef, w, role, record, borrow, n=10, update=update_b480
    )


FITS = prev.FITS
ROLES = (*prev.ROLES, "pool", "rotate")


def fit_b480(batch, coef):
    return prev.fit_a480(batch, coef), *a.train478(batch, coef, FITS, path_b480)


def research_b480(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_a480(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["sharing480"] = pred.pop("switch")
    pred["sharing_check480"] = pred.pop("switch_check")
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
        "separate",
        "b480",
        ROLES,
        path_b480,
    )


def study(seeds):
    return a.run_study475(seeds, research_b480, fit_b480)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
