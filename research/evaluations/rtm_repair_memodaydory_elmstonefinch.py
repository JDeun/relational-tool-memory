"""Direct trust toward the contrast between leading public answers."""

import json

import rtm_repair_memodaydory_ravencliffauk as prev
import torch
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(460301001, 460301009)


def ranking482(p, agreement, confidence, delta, mask, tab, role):
    high = p.amax(1, keepdim=True)
    win = p >= high - 1.0e-12
    second = p.masked_fill(win, -1.0).amax(1, keepdim=True)
    alt = (~win) & (p >= second - 1.0e-12)
    rank = win.to(p.dtype) - alt.to(p.dtype) / alt.sum(1, keepdim=True).clamp_min(1)
    rank = torch.where(win.sum(1, keepdim=True) == 1, rank, 0.0)
    base = (tab * rank[:, None, :]).sum(2).reshape(len(p), 10, 2)
    right = torch.where(mask[:, :, None], base.flip(-1), base)
    score = torch.stack((base, right), 1)
    if role != "rawrank":
        score = score - (p * rank).sum(1)[:, None, None, None]
    return delta * (-score if role == "opposite" else score)


def score_b482(x, h, mask, tab, dense, w, role):
    return prev.score482(x, h, mask, tab, dense, w, role, argument=ranking482)


def path_b482(context, coef, w, role="live", record=False, borrow=None):
    return prev.path_a482(context, coef, w, role, record, borrow, score=score_b482)


FITS = (*prev.FITS, "rawrank")
ROLES = (*prev.ROLES, "opposite", "rawrank")


def fit_b482(batch, coef):
    return prev.fit_a482(batch, coef), *a.train478(batch, coef, FITS, path_b482)


def research_b482(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_a482(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["spread482"] = pred.pop("switch")
    pred["spread_check482"] = pred.pop("switch_check")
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
        "ranking",
        "b482",
        ROLES,
        path_b482,
    )


def study(seeds):
    return a.run_study475(seeds, research_b482, fit_b482)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
