"""Rescale only the double-centered interaction on the active support."""

import json

import rtm_repair_memodaydory_ambleseaauk as prev
import torch
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(462301001, 462301009)
FITS = prev.FITS
ROLES = (*prev.ROLES, "fixed", "minority")


def change_b483(x, d, role):
    if role == "minority":
        d = (1.0 - x) / 4
    if role == "fixed":
        return prev.change483(x, d, role)
    residual = torch.where(x > 0.0, prev.change483(x, d, role), 0.0)
    limit = residual.abs().amax((1, 2, 3), keepdim=True).clamp_min(0.05)
    return residual / limit


def score_b483(x, h, mask, tab, dense, w, role):
    return prev.score483(x, h, mask, tab, dense, w, role, change=change_b483)


def path_b483(
    context, coef, w, role="live", record=False, borrow=None, *, score=score_b483
):
    return prev.path_a483(context, coef, w, role, record, borrow, score=score)


def fit_b483(batch, coef):
    return prev.fit_a483(batch, coef), *a.train478(batch, coef, FITS, path_b483)


def research_b483(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_a483(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["interaction483"] = pred.pop("switch")
    pred["interaction_check483"] = pred.pop("switch_check")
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
        "normalized",
        "b483",
        ROLES,
        path_b483,
    )


def study(seeds):
    return a.run_study475(seeds, research_b483, fit_b483)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
