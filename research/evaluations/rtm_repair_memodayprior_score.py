"""R8675. Separate subject identification from reuse and confirm selected old days."""

import numpy as np
import rtm_repair_memodayprior_data as data
from rtm_repair_memodayhazard_score import bounds
from rtm_repair_memodayprior_service import generate, observe
from rtm_repair_memodaystatus_grade import grade
from rtm_repair_memodaystatus_sql import generate as states


def split(locked):
    ep = data.prior.read(8668)
    target = data.prior.read(8672)["target"]
    perm = data.prior.permutation()
    flag = states(866702, 32)[1]["status"]
    same = ep["histFlags"][:, :, None, :] == flag
    q = (ep["histDay"] == ep["histDates"][..., 0])[:, :, None, None]
    keep = q == same
    blind = np.where(keep, ep["dates"][:, 0, None, None], ep["dates"][:, 1, None, None])
    pred = locked["prediction"]
    both = np.moveaxis(blind, -1, 0)
    joint = np.concatenate((pred, np.broadcast_to(both, (2, 3, *both.shape))), axis=2)
    equal = same[..., 0] == same[..., 1]
    if (equal.sum(2) != 2).any():
        raise ValueError("Expected two equal and two conflicting states per account")
    hit = joint == target[perm]
    rates = np.stack([hit[..., m].mean((1, 3)) for m in (equal, ~equal)], axis=1)
    scored = grade(joint[:, :, :, perm.argsort()], target, flag)
    return {
        "split": rates,
        "blindRate": scored["rate"][:, :, -2:],
        "blindGap": scored["delta"][:, :, -2:],
        "blindCI": scored["interval"][:, :, -2:],
    }


def replay(x, observed, raw, model, locked):
    p = x["prompt"]
    old_day = np.where(observed < 0, x["receipt"], observed)
    kept = old_day == x["offers"][..., 0]
    same = x["prior"] == x["current"]
    s = np.where(kept[..., None] == same, 1, -1)
    code = 2 * (s[..., 0] < 0).astype(int) + (s[..., 1] < 0)
    dates = x["dates"]

    def day(score):
        return np.where(score >= 0, dates[..., 0], dates[..., 1])

    chosen = day(raw["score"][:, p, code])
    output = raw["values"].argmax(-1)[
        np.arange(3)[:, None, None, None, None], p, chosen
    ]
    text = (s[0] * locked["text"][0, p]).sum(-1)
    hidden = (s[0] * locked["hidden"][model, 1, p]).sum(-1)
    subject = np.where(locked["subject"][p] == 0, s[0, ..., 0], s[0, ..., 1])
    direct = day(np.stack([text, hidden, subject, s[0, ..., 0]]))
    return np.concatenate((output, np.broadcast_to(direct, (3, *direct.shape))), axis=1)


def report():
    x = data.read(8674)
    public, private = generate()
    for k, v in public.items():
        np.testing.assert_array_equal(v, x[k])
    observed, calls = observe(x["mask"], public, private)
    locked = data.prior.read(8671)
    pred = np.stack(
        [replay(x, observed, data.prior.read(8669 + i), i, locked) for i in range(2)]
    )
    rule = data.prior.permutation()[x["prompt"]] % 4
    flag = np.take_along_axis(x["current"], (rule // 2)[..., None], axis=-1)[..., 0]
    target = np.where(flag == rule % 2, x["dates"][..., 0], x["dates"][..., 1])
    hits = pred == target
    rate = hits.mean((1, 4, 5)).transpose(0, 2, 1)
    delta = rate[:, :, :1] - rate[:, :, 1:]
    ci = bounds(hits)
    threshold = np.array([0.01] + [0.02] * 7)
    wins = (delta >= threshold) & (ci[..., 0] > 0)
    return {
        "run": 8675,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8668, 8669, 8670, 8671, 8672, 8674)],
        "arms": data.ARMS,
        "layout": "Updated past delivery only. Independent groups of eight in stable then reversed environments. Split diagnostic on R8672 is not fresh confirmation.",
    }, {
        "observed": observed,
        "calls": calls,
        "pred": pred,
        "target": target,
        "rate": rate,
        "delta": delta,
        "interval": ci,
        "wins": wins,
        "corrected": (hits[:, :, 0] & ~hits[:, :, 2]).sum((-2, -1)),
        "damaged": (~hits[:, :, 0] & hits[:, :, 2]).sum((-2, -1)),
        **split(locked),
    }


if __name__ == "__main__":
    data.io.save(data.file(8675, "score"), *report())
