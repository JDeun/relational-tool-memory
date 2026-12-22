"""Compare the internal paths and choose the strongest direct control within each resample."""

import numpy as np
from rtm_repair_memopair_observe import draws, interval


def advantage(n):
    # plain, ignore nearest, no check, wrong reply, no history, final layer,
    # query off, writes off, hard write, matched rule, best direct, chosen vs current and past
    ref = np.concatenate(
        (n[..., [1, 2, 7, 21, 6, 4, 3, 8, 5, 9]], n[..., 10:21].max(-1, keepdims=True)),
        -1,
    )
    return np.concatenate((n[..., :1] - ref, n[..., 23:24] - n[..., [0, 22]]), -1) / 128


def select(h, reply, observed):
    m = np.arange(2)[:, None]
    i = np.arange(128)
    now = h["actions"][m, i, reply]
    past = h["past"][m, i, observed]
    chosen = np.where(
        h["audit"][..., None, None],
        past,
        np.concatenate((now[..., :1], now[..., 10:21]), -1),
    )
    return np.concatenate(
        (now, past[..., :1], chosen[..., :1], past[..., 1:], chosen[..., 1:]), -1
    )


def results(actions, target, keep, group, h):
    if (
        actions.shape != (2, 128, 8, 46)
        or actions.dtype != bool
        or keep.shape != (2, 128, 8)
        or not (keep.sum(2) == 7).all()
    ):
        raise ValueError("Invalid panel")
    hit = (actions == target[None, :, :, None]) & keep[..., None]
    complete = hit.sum(2) == 7
    counts = complete.sum(1)
    delta = advantage(counts)
    ci = interval(advantage(draws(group, 827205) @ complete.astype(int)))
    passes = (ci[..., 0] > 0) & (128 * delta >= np.array([2, 2, 8, 8, 8] + [2] * 8))
    useful = passes[:, :2].all(1)
    evidence = passes[:, 2:5].all(1) & h["restored"] & h["general"]
    tie = h["tie"] > 1
    win = complete[..., 0, None]
    return {
        "counts": counts,
        "rows": hit.sum((1, 2)),
        "delta": delta,
        "interval": ci,
        "discount": useful,
        "evidence": evidence,
        "internal": useful & evidence & passes[:, 5:11].all(1),
        "route": passes[:, 11:].all(1),
        "tied": tie.sum(1),
        "tiedCounts": (complete & tie[..., None]).sum(1),
        "won": (win & ~complete & tie[..., None]).sum(1),
        "lost": (~win & complete & tie[..., None]).sum(1),
    }
