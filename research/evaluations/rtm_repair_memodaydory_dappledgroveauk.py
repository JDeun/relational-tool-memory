"""Use transported pair differences with a learned signed group coefficient."""

import json

import rtm_repair_memodaydory_orchardhillkite as prev
import torch
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(464501001, 464501009)
FITS = (*prev.FITS, "flat", "nomoments")
ROLES = (*prev.ROLES, "flat", "nomoments", "regular")


def first_c484(x, h, g, mask, tab, dense, role, w, p):
    if role in ("between", "global", "regular"):
        return prev.first_b484(x, h, g, mask, tab, dense, role, w, p)
    ids = prev.prev.slots484(mask).flatten(1)
    read = tab.gather(1, ids[:, :, None].expand(-1, -1, 4))
    group = (read[:, :, None, :] == read[:, None, :, :]).all(-1)
    if role in ("wire", "pairwise"):
        group = group & (ids[:, :, None] // 2 == ids[:, None, :] // 2)
    if role in ("bit", "pairwise"):
        group = group & (ids[:, :, None] % 2 == ids[:, None, :] % 2)
    X = x.flatten(1)
    tag = (g if role == "firstscore" else h).flatten(1)
    mass = group * X[:, None, :]
    m = mass.sum(-1)
    denom = torch.where(m > 0.0, m, 1.0)
    cond = mass / denom[:, :, None]
    b = (cond * tag[:, None, :]).sum(-1)
    v = (cond * (tag[:, None, :] - b[:, :, None]).square()).sum(-1)
    a0 = (cond * g.flatten(1)[:, None, :]).sum(-1)
    if role == "nomoments":
        b, v = b * 0.0, v * 0.0
    f = torch.stack((m, b, v, a0), -1)
    if role == "flat":
        f = f * 0.0
    tau = (2.0 * (((f @ w[:40].reshape(4, 10) + w[40:50]).tanh()) @ w[50:])).tanh()
    if role == "firsttag":
        tau = torch.ones_like(tau)
    if role == "firstflip":
        tau = -tau
    if role == "alternate":
        first = torch.where(group, ids[:, None, :], 20).amin(-1)
        tau = torch.where((first // 2 + first % 2) % 2 == 0, -tau, tau)
    diff = tag[:, :, None] - tag[:, None, :]
    delta = diff / 2.0 if role == "firstplain" else (8.0 * diff).tanh()
    if dense:
        flux = X[:, :, None] * mass * delta
        r = (tau / denom) * flux.sum(-1) / torch.where(X > 0.0, X, 1.0)
    else:
        r = tau * (cond * delta).sum(-1)
    if role == "skipread":
        r = torch.zeros_like(r)
    return torch.where(X > 0.0, r, 0.0).reshape_as(x)


def path_c484(context, coef, w, role="live", record=False, borrow=None):
    return prev.path_b484(context, coef, w, role, record, borrow, first=first_c484)


def fit_c484(batch, coef):
    return prev.fit_b484(batch, coef), *a.train478(batch, coef, FITS, path_c484)


def research_c484(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_b484(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["classes484"] = pred.pop("switch")
    pred["classes_check484"] = pred.pop("switch_check")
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
        "paired",
        "c484",
        ROLES,
        path_c484,
    )


def study(seeds):
    return a.run_study475(seeds, research_c484, fit_c484)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
