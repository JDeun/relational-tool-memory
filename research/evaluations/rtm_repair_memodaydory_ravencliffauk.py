"""Increase only the deviation from posterior-mean trust in verified evidence."""

import json

import rtm_repair_memodaydory_lagoonbirchkite as prev
import torch
from rtm_repair_memodaydory_winterbraefinch import a, path481

SEEDS = range(460101001, 460101009)
FITS = (*prev.FITS, "nodir", "common")
ROLES = (*prev.ROLES, "nodir", "plain", "common", "against", "offset")


def scale482(x, u, role):
    mid = (x * u).sum((1, 2, 3), keepdim=True)
    beta = {"plain": 1.0, "common": 0.0, "against": -8.0}.get(role, 8.0)
    return ((0.0 if role == "offset" else mid) + beta * (u - mid)).tanh()


def argument482(p, agreement, confidence, delta, mask, tab, role):
    return delta * (agreement - confidence)


def score482(x, h, mask, tab, dense, w, role, *, argument=argument482, scale=scale482):
    def mean(t):
        return (x * t).sum((1, 2, 3), keepdim=True)

    b = mean(h)
    diff = h - b
    p = a.read476(x, mask, tab, dense)
    conf = p.square().sum(1)[:, None, None, None]
    base = (tab * p[:, None, :]).sum(2).reshape(len(x), 10, 2)
    right = torch.where(mask[:, :, None], base.flip(-1), base)
    agreement = torch.stack((base, right), 1)
    direct = argument(p, agreement, conf, diff, mask, tab, role)
    if role in ("blind", "nodir"):
        direct = torch.zeros_like(h)
    if role == "blind":
        conf = torch.zeros_like(conf)
    f = torch.stack((b.expand_as(x), diff, conf.expand_as(x), direct), -1)
    hidden = (f @ w[:40].reshape(4, 10) + w[40:50]).tanh()
    alpha = scale(x, hidden @ w[50:], role)
    score = h * alpha
    center = mean(score)
    dev = score - center
    summary = torch.cat((b, mean(diff.square()), conf, center), 1).flatten(1)
    log = torch.cat((summary, prev.prev.flatten481(alpha)), 1)
    return x.new_full((len(x),), 0.45), dev, log, a.read476(x * dev, mask, tab, dense)


def path_a482(
    context, coef, w, role="live", record=False, borrow=None, *, score=score482
):
    return path481(
        context,
        coef,
        w,
        role,
        record,
        borrow,
        width=40,
        reducer=prev.prev.flatten481,
        carry=prev.prev.carry_b481,
        expand=prev.prev.unfold481,
        score=score,
    )


def fit_a482(batch, coef):
    return prev.fit_c481(batch, coef), *a.train478(batch, coef, FITS, path_a482)


def research_a482(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_c481(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["selective481"] = pred.pop("switch")
    pred["selective_check481"] = pred.pop("switch_check")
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
        "spread",
        "a482",
        ROLES,
        path_a482,
    )


def study(seeds):
    return a.run_study475(seeds, research_a482, fit_a482)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
