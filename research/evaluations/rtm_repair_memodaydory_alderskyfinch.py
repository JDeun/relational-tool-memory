"""Use local confirmation and contradiction signals with a shared response rule."""

import json

import rtm_repair_memodaydory_lakebirchwren as prev
import torch
from rtm_repair_memodaydory_foxtailmeadowauk import (
    close,
    equiv475,
    experiment475,
    run_study475,
    train475,
)

SEEDS = range(446501001, 446501009)


def signal475(x, y):
    v = x + y
    return (x - y) / torch.where(v > 0, v, 1.0)


def write_c475(x, y, mask, tab, w, role):
    h = signal475(x, y)
    group = signal475(x.sum((1, 3)), y.sum((1, 3)))[:, None, :, None].expand_as(h)
    effective = signal475(equiv475(x, mask).sum(1), equiv475(y, mask).sum(1))
    shared = equiv475(effective[:, None].expand_as(x), mask)
    r = prev.rows475(mask, tab)
    change = (x - y).flatten(1)[:, None] @ r
    answer = (change @ r.transpose(1, 2)).reshape_as(x)
    features = torch.stack((h, group, shared, answer), -1).reshape(len(x), 40, 4)
    v = w.view(10, 6)
    bias = v[:, 4]
    score = ((features @ v[:, :4].T + bias).tanh() - bias.tanh()) @ v[:, 5]
    if role == "plain":
        score = torch.zeros_like(score)
    if role != "learn":
        score = score + 2 * h.flatten(1)
    if role == "reverse":
        score = -score
    if role == "rotate":
        score = score.reshape_as(x).roll(1, 2).flatten(1)
    mass = x.flatten(1)
    score = torch.where(mass > 0, score, 0.0)
    if role == "euclid":
        q = prev.remove475(mass[:, :, None] * r, score)
    else:
        root = mass.sqrt()
        d = prev.remove475(root[:, :, None] * r, root * score)
        q = d / torch.where(root > 0, root, 1.0)
    q = torch.where(mass > 0, q, 0.0)
    q = 0.9 * q / q.abs().amax(1, keepdim=True).clamp_min(1.0)
    return x * (1 + q.reshape_as(x))


def fit_c475(batch, coef):
    return prev.fit_b475(batch, coef), *train475(
        batch, coef, write_c475, ("live", "output", "learn")
    )


def research_c475(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary = trained
    info, previous = prev.research_b475(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["plane475"] = pred.pop("switch")
    pred["plane_check475"] = pred.pop("switch_check")

    def extra(run, states, still, tm):
        for mode in ("plain", "euclid", "learn"):
            alt = run(mode, fitted["learn" if mode == "learn" else "live"])[0]
            pred[mode + "_c475"] = alt
            errors.append(close(alt[tm <= 0], still[0][tm <= 0]))

    return experiment475(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        fitted,
        diary,
        write_c475,
        "local",
        "c475",
        extra,
    )


def study(seeds):
    return run_study475(seeds, research_c475, fit_c475)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
