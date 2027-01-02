"""Gate the centered update with the current support for verified evidence."""

import json

import rtm_repair_memodaydory_berrycrestlark as prev
import torch
from rtm_repair_memodaydory_ambleseaauk import mean483
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(462501001, 462501009)
FITS = (*prev.FITS, "flatgate", "nohistory")
ROLES = (*prev.ROLES, "always", "invertgate", "flatgate", "nohistory")


def gate483(x, h, confidence, w, role):
    if role in ("always", "minority", "fixed"):
        return x.new_ones(len(x))
    b = mean483(x, h)
    spread = mean483(x, (h - b).square())
    if role in ("nohistory", "scoreonly"):
        b, spread = torch.zeros_like(b), torch.zeros_like(spread)
    features = torch.stack(
        (b.flatten(), spread.flatten(), mean483(x, x).flatten(), confidence), 1
    )
    if role == "flatgate":
        features = torch.zeros_like(features)
    arg = (features @ w[:40].reshape(4, 10) + w[40:50]).tanh() @ w[50:]
    q = (1.0 + torch.tanh(2.0 * arg)) / 2
    return 1.0 - q if role == "invertgate" else q


def score_c483(x, h, mask, tab, dense, w, role):
    eta, dev, log, cov = prev.score_b483(x, h, mask, tab, dense, w, role)
    q = gate483(x, h, log[:, 3], w, role)
    return q * eta, dev, log, cov


def path_c483(
    context, coef, w, role="live", record=False, borrow=None, *, score=score_c483
):
    return prev.path_b483(context, coef, w, role, record, borrow, score=score)


def fit_c483(batch, coef):
    return prev.fit_b483(batch, coef), *a.train478(batch, coef, FITS, path_c483)


def research_c483(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_b483(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["normalized483"] = pred.pop("switch")
    pred["normalized_check483"] = pred.pop("switch_check")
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
        "gated",
        "c483",
        ROLES,
        path_c483,
    )


def study(seeds):
    return a.run_study475(seeds, research_c483, fit_c483)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
