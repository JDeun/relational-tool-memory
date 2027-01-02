"""Retain shared verification evidence in the leading-answer contrast."""

import json

import rtm_repair_memodaydory_elmstonefinch as prev
import torch
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(460501001, 460501009)


def score_c482(x, h, mask, tab, dense, w, role):
    if role == "pooled":
        h = (x * h).sum((1, 2, 3), keepdim=True).expand_as(x)
    if role == "unit":
        h = torch.ones_like(h)

    def signal(p, agreement, confidence, delta, mask, tab, role):
        value = delta if role == "centered" else h
        return prev.ranking482(p, agreement, confidence, value, mask, tab, role)

    return prev.prev.score482(x, h, mask, tab, dense, w, role, argument=signal)


def path_c482(context, coef, w, role="live", record=False, borrow=None):
    return prev.prev.path_a482(context, coef, w, role, record, borrow, score=score_c482)


FITS = (*prev.FITS, "pooled", "unit")
ROLES = (*prev.ROLES, "pooled", "unit", "centered")


def fit_c482(batch, coef):
    return prev.fit_b482(batch, coef), *a.train478(batch, coef, FITS, path_c482)


def research_c482(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_b482(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["ranking482"] = pred.pop("switch")
    pred["ranking_check482"] = pred.pop("switch_check")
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
        "absolute",
        "c482",
        ROLES,
        path_c482,
    )


def study(seeds):
    return a.run_study475(seeds, research_c482, fit_c482)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
