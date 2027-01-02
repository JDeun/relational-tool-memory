"""Balance hidden mass over states sharing all four readout probabilities."""

import json

import rtm_repair_memodaydory_heathridgefinch as prev
import torch
from rtm_repair_memodaydory_ambleseaauk import mean483, pair483
from rtm_repair_memodaydory_ochrepeakmurre import unfold481
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(464301001, 464301009)
FITS = (*prev.FITS, "pairwise")
ROLES = (*prev.ROLES, "pairwise", "wire", "bit")


def groups484(x, d, mask, tab, dense, role):
    slots = prev.slots484(mask).flatten(1)
    if dense:
        ids = slots
        read = tab.gather(1, ids[:, :, None].expand(-1, -1, 4))
        mass = x.flatten(1)
        total = (x * d).flatten(1)
    else:
        ids = torch.arange(20)[None, :].expand(len(x), -1)
        read = tab
        mass = (x[:, 0] + prev.reflect484(x[:, 1], mask)).flatten(1)
        value = x * d
        total = (value[:, 0] + prev.reflect484(value[:, 1], mask)).flatten(1)
    group = (read[:, :, None, :] == read[:, None, :, :]).all(-1)
    if role in ("wire", "pairwise"):
        group = group & (ids[:, :, None] // 2 == ids[:, None, :] // 2)
    if role in ("bit", "pairwise"):
        group = group & (ids[:, :, None] % 2 == ids[:, None, :] % 2)
    denom = (group * mass[:, None, :]).sum(-1)
    avg = (group * total[:, None, :]).sum(-1) / torch.where(denom > 0.0, denom, 1.0)
    first = torch.where(group, ids[:, None, :], 20).amin(-1)
    if not dense:
        avg = avg.gather(1, slots)
        first = first.gather(1, slots)
    return avg.reshape_as(x), first.reshape_as(x)


def first_b484(x, h, g, mask, tab, dense, role, w, p):
    name = {"firstscore": "scoreonly", "firsttag": "tagonly"}.get(role, "live")
    d = pair483(x, h, g, dense, name)
    center, first = groups484(x, d, mask, tab, dense, role)
    if role == "between":
        r = center - mean483(x, d)
    elif role == "global":
        r = d - mean483(x, d)
    else:
        r = d - center
    if role == "firstflip":
        r = -r
    if role == "alternate":
        r = torch.where((first // 2 + first % 2) % 2 == 0, -r, r)
    if role == "skipread":
        r = torch.zeros_like(r)
    return prev.rescale484(x, r, role)


def path_b484(
    context, coef, w, role="live", record=False, borrow=None, *, first=first_b484
):
    at = context[2]
    steps = iter(range(len(context[3])))

    def score(x, h, mask, tab, dense, w0, _role):
        t = next(steps)
        eta, dev, log, cov = prev.base.score_b483(x, h, mask, tab, dense, w0, role)
        selected = (at >= 0) & (at + 1 == t)
        if selected.any():
            g = unfold481(log[:, 4:], x)
            p = a.read476(x, mask, tab, dense)
            early = first(x, h, g, mask, tab, dense, role, w0, p)
            dev = torch.where(selected[:, None, None, None], early, dev)
            cov = a.read476(x * dev, mask, tab, dense)
            if record:
                assert early.abs().amax() <= 1.0 + 1.0e-10
                assert cov[selected].abs().amax() < 1.0e-10
        return eta, dev, log, cov

    return prev.base.path_b483(
        context,
        coef,
        w,
        "pastonly" if role == "skipread" else role,
        record,
        borrow,
        score=score,
    )


def fit_b484(batch, coef):
    return prev.fit_a484(batch, coef), *a.train478(batch, coef, FITS, path_b484)


def research_b484(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_a484(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["within484"] = pred.pop("switch")
    pred["within_check484"] = pred.pop("switch_check")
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
        "classes",
        "b484",
        ROLES,
        path_b484,
    )


def study(seeds):
    return a.run_study475(seeds, research_b484, fit_b484)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
