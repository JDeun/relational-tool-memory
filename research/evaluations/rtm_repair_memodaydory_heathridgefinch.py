"""Only change hidden mass within each current readout pair on the first write."""

import json

import rtm_repair_memodaydory_berrycrestlark as base
import rtm_repair_memodaydory_mistedbrookfinch as prev
import torch
from rtm_repair_memodaydory_ambleseaauk import mean483, pair483
from rtm_repair_memodaydory_ochrepeakmurre import unfold481
from rtm_repair_memodaydory_winterbraefinch import a

SEEDS = range(464101001, 464101009)
FITS = ("live", "open", "between", "firstscore", "firsttag", "nodir")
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
    "firstflip",
    "alternate",
    "between",
    "global",
    "firstscore",
    "firsttag",
    "firstplain",
    "skipread",
)


def reflect484(x, mask):
    return torch.where(mask[:, :, None], x.flip(-1), x)


def slots484(mask):
    i = torch.arange(20).reshape(1, 10, 2).expand(len(mask), -1, -1)
    return torch.stack((i, reflect484(i, mask)), 1)


def center484(x, d, mask, dense):
    if dense:
        cells = slots484(mask).flatten(1)
        book = (cells[:, :, None] == torch.arange(20)[None, None, :]).to(x.dtype)
        mass = (book * x.flatten(1)[:, :, None]).sum(1)
        total = (book * (x * d).flatten(1)[:, :, None]).sum(1)
        avg = total / torch.where(mass > 0.0, mass, 1.0)
        return (avg[:, None, :] * book).sum(2).reshape_as(x)
    mass = x[:, 0] + reflect484(x[:, 1], mask)
    total = x[:, 0] * d[:, 0] + reflect484(x[:, 1] * d[:, 1], mask)
    avg = total / torch.where(mass > 0.0, mass, 1.0)
    return torch.stack((avg, reflect484(avg, mask)), 1)


def rescale484(x, r, role, floor=0.05):
    r = torch.where(x > 0.0, r, 0.0)
    if role == "firstplain":
        return r
    return r / r.abs().amax((1, 2, 3), keepdim=True).clamp_min(floor)


def first_a484(x, h, g, mask, dense, role, w, p):
    name = {"firstscore": "scoreonly", "firsttag": "tagonly"}.get(role, "live")
    d = pair483(x, h, g, dense, name)
    center = center484(x, d, mask, dense)
    if role == "between":
        r = center - mean483(x, d)
    elif role == "global":
        r = d - mean483(x, d)
    else:
        r = d - center
    if role == "firstflip":
        r = -r
    if role == "alternate":
        cells = slots484(mask)
        r = torch.where((cells // 2 + cells % 2) % 2 == 0, -r, r)
    if role == "skipread":
        r = torch.zeros_like(r)
    return rescale484(x, r, role)


def path_a484(
    context, coef, w, role="live", record=False, borrow=None, *, first=first_a484
):
    at = context[2]
    steps = iter(range(len(context[3])))

    def score(x, h, mask, tab, dense, w0, _role):
        t = next(steps)
        eta, dev, log, cov = base.score_b483(x, h, mask, tab, dense, w0, role)
        selected = (at >= 0) & (at + 1 == t)
        if selected.any():
            g = unfold481(log[:, 4:], x)
            p = a.read476(x, mask, tab, dense)
            early = first(x, h, g, mask, dense, role, w0, p)
            dev = torch.where(selected[:, None, None, None], early, dev)
            cov = a.read476(x * dev, mask, tab, dense)
            if record:
                assert early.abs().amax() <= 1.0 + 1.0e-10
                assert cov[selected].abs().amax() < 1.0e-10
        return eta, dev, log, cov

    return base.path_b483(
        context,
        coef,
        w,
        "pastonly" if role == "skipread" else role,
        record,
        borrow,
        score=score,
    )


def fit_a484(batch, coef):
    return prev.fit_c483(batch, coef), *a.train478(batch, coef, FITS, path_a484)


def research_a484(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_c483(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["gated483"] = pred.pop("switch")
    pred["gated_check483"] = pred.pop("switch_check")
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
        "within",
        "a484",
        ROLES,
        path_a484,
    )


def study(seeds):
    return a.run_study475(seeds, research_a484, fit_a484)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
