"""Modulate a centered posterior write separately at each sign, bit and wire."""

import json

import rtm_repair_memodaydory_ochrepeakmurre as prev
import torch
from rtm_repair_memodaydory_winterbraefinch import FITS, ROLES, a, path481

SEEDS = range(458501001, 458501009)


def selective481(x, h, mask, tab, dense, w, role):
    def mean(t):
        return (x * t).sum((1, 2, 3), keepdim=True)

    b = mean(h)
    diff = h - b
    p = a.read476(x, mask, tab, dense)
    conf = p.square().sum(1)[:, None, None, None]
    # Per-state probability of agreement with an independent draw from p.
    base = (tab * p[:, None, :]).sum(2).reshape(len(x), 10, 2)
    right = torch.where(mask[:, :, None], base.flip(-1), base)
    agreement = torch.stack((base, right), 1)
    direct = diff * (agreement - conf)
    if role in ("blind", "nodir"):
        direct = torch.zeros_like(h)
    if role == "blind":
        conf = torch.zeros_like(conf)
    f = torch.stack((b.expand_as(x), diff, conf.expand_as(x), direct), -1)
    hidden = (f @ w[:40].reshape(4, 10) + w[40:50]).tanh()
    score = h * (hidden @ w[50:]).tanh()
    center = mean(score)
    dev = score - center
    summary = torch.cat((b, mean(diff.square()), conf, center), 1).flatten(1)
    return (
        x.new_full((len(x),), 0.45),
        dev,
        summary,
        a.read476(x * dev, mask, tab, dense),
    )


def path_c481(context, coef, w, role="live", record=False, borrow=None):
    return path481(
        context,
        coef,
        w,
        role,
        record,
        borrow,
        width=40,
        reducer=prev.flatten481,
        carry=prev.carry_b481,
        expand=prev.unfold481,
        score=selective481,
    )


def fit_c481(batch, coef):
    return prev.fit_b481(batch, coef), *a.train478(
        batch, coef, (*FITS, "nodir"), path_c481
    )


def research_c481(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_b481(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["detail481"] = pred.pop("switch")
    pred["detail_check481"] = pred.pop("switch_check")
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
        "selective",
        "c481",
        (*ROLES, "nodir"),
        path_c481,
    )


def study(seeds):
    return a.run_study475(seeds, research_c481, fit_c481)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
