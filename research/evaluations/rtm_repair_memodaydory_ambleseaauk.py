"""Isolate an interaction by centering the score and the transported label."""

import json

import rtm_repair_memodaydory_pinefrostkite as prev
import torch
from rtm_repair_memodaydory_elmstonefinch import ranking482
from rtm_repair_memodaydory_ochrepeakmurre import flatten481, unfold481
from rtm_repair_memodaydory_ravencliffauk import path_a482, scale482
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(462101001, 462101009)
FITS = ("live", "open", "scoreonly", "tagcenter", "scorecenter", "nodir")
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
    "nodir",
    "plain",
    "opposite",
    "scoreonly",
    "tagonly",
    "tagcenter",
    "scorecenter",
    "raw",
    "independent",
    "constant",
)


def mean483(x, y):
    return (x * y).sum((1, 2, 3), keepdim=True)


def pair483(x, h, g, dense, role):
    if role == "scoreonly":
        return g / 4
    if role == "tagonly":
        return h / 4
    if role == "tagcenter":
        return g * (h - mean483(x, h)) / 4
    if role == "scorecenter":
        return (g - mean483(x, g)) * h / 4
    if role == "raw":
        return g * h / 4
    if dense or role == "independent":
        weights = flatten481(x)
        joint = flatten481(g)[:, :, None] * flatten481(h)[:, None, :]
        rows = (joint * weights[:, None, :]).sum(2, keepdim=True)
        cols = (joint * weights[:, :, None]).sum(1, keepdim=True)
        total = (rows * weights[:, :, None]).sum(1, keepdim=True)
        residual = (joint - rows - cols + total) / 4
        if role == "independent":
            return unfold481((residual * weights[:, None, :]).sum(2), x)
        return unfold481(residual.diagonal(dim1=1, dim2=2), x)
    return (g - mean483(x, g)) * (h - mean483(x, h)) / 4


def change483(x, d, role):
    return d - mean483(x, d)


def score483(x, h, mask, tab, dense, w, role, *, change=change483, pair=pair483):
    p = a.read476(x, mask, tab, dense)
    conf = p.square().sum(1)[:, None, None, None]
    power = mean483(x, x)
    direct = ranking482(p, None, None, torch.ones_like(x), mask, tab, role)
    if role in ("nodir", "blind"):
        direct = torch.zeros_like(x)
    if role == "blind":
        conf = torch.zeros_like(conf)
    features = torch.stack((x, power.expand_as(x), conf.expand_as(x), direct), -1)
    hidden = (features @ w[:40].reshape(4, 10) + w[40:50]).tanh()
    g = scale482(x, hidden @ w[50:], role)
    if role == "constant":
        g = torch.ones_like(x)
    d = pair(x, h, g, dense, role)
    dev = change(x, d, role)
    summary = torch.cat((mean483(x, h), mean483(x, g), power, conf), 1).flatten(1)
    log = torch.cat((summary, flatten481(g)), 1)
    return x.new_full((len(x),), 0.45), dev, log, a.read476(x * dev, mask, tab, dense)


def path_a483(
    context, coef, w, role="live", record=False, borrow=None, *, score=score483
):
    return path_a482(context, coef, w, role, record, borrow, score=score)


def fit_a483(batch, coef):
    return prev.fit_c482(batch, coef), *a.train478(batch, coef, FITS, path_a483)


def research_a483(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_c482(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["absolute482"] = pred.pop("switch")
    pred["absolute_check482"] = pred.pop("switch_check")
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
        "interaction",
        "a483",
        ROLES,
        path_a483,
    )


def study(seeds):
    return a.run_study475(seeds, research_a483, fit_a483)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
