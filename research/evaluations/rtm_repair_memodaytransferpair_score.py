"""R9327. Estimate context-paired effects of the two representation choices."""

import numpy as np
import rtm_repair_memodaytransferpair_data as m
from rtm_repair_memodayfocuspair_score import grade as original
from rtm_repair_memodayfreshpair_score import paired_difference, partner_flips

SEED = 932701


def contrasts(by):
    clean = by[:, 0]
    hh, hz, zh, zz = clean[:, 0], clean[:, 10], clean[:, 11], clean[:, 7]
    return np.stack(
        [
            hz - zz,
            hh - hz,
            zh - zz,
            hh - zh,
            (hh - hz) - (zh - zz),
            hz - clean[:, 6],
            hz - clean[:, 8],
            hz - clean[:, 9],
            by[:, 1, 10] - by[:, 1, 0],
        ],
        axis=1,
    )


def grade(bank, policy, panels):
    signs = policy["direction"]
    labels = m.focus.labels(bank["index"])
    target = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    pred = policy["pred"]
    scores = policy["scores"]
    good = pred == target
    mask = labels[..., 0] != labels[..., 1]
    by = good.reshape(2, 3, 12, 2, 16, 16).sum((3, 5))
    clean = by[:, 0]
    draw = np.random.default_rng(SEED).integers(16, size=(4096, 16))
    ci = paired_difference(clean[:, :1] - clean, draw)
    contrast = contrasts(by)
    bounds = paired_difference(contrast, draw)
    effect = contrast.sum(-1).astype(float)
    # Group by training representation, then compare the two inference choices.
    paths = pred[:, 0][:, [0, 10, 11, 7]].reshape(2, 2, 2, 2, 64, 4)
    flips = partner_flips(bank["index"], signs[0], paths)[:, 0]
    hits = good.sum((3, 4, 5))
    agree = good[..., ~mask].sum((-2, -1))
    both = good.all(3)[..., mask].sum(-1)
    joint = good.reshape(2, 3, 12, 2, 16, 2, 2, 4).all((3, 5)).sum((-1, -2, -3))
    flags = []
    for i, name in enumerate(m.fresh.MODELS):
        old = {"direction": signs, "scores": scores[i, :, :10], "pred": pred[i, :, :10]}
        flags.append(
            original(old, labels, m.fresh.training(name), panels[i], seed=SEED)
        )
    gates = {
        key: np.array([x[key] for x in flags])
        for key in ("stable", "useful", "focused", "direct", "candidate")
    }
    gates["stable"] &= (scores[:, 0] == scores[:, 2]).all((1, 2, 3, 4))
    for key in ("useful", "focused", "direct", "candidate"):
        gates[key] &= gates["stable"]
    training = gates["stable"] & (effect[:, 0] >= 8) & (bounds[:, 0, 0] > 0)
    replace = (
        gates["stable"]
        & (effect[:, 1] <= 4)
        & (bounds[:, 1, 1] <= 4)
        & (flips[:, 1] == 0)
    )
    safe = replace & (effect[:, 8] >= -4)
    practical = (
        safe
        & training
        & (effect[:, 5:8] >= 8).all(1)
        & (bounds[:, 5:8, 0] > 0).all(1)
        & (both[:, 0, 10] >= 80)
        & (joint[:, 0, 10] >= 64)
    )
    internal = gates["candidate"] & (effect[:, 1] >= 8) & (bounds[:, 1, 0] > 0)
    return {
        "hits": hits,
        "agree": agree,
        "conflict": hits - agree,
        "both": both,
        "different": (pred[..., 0, :, :] != pred[..., 1, :, :])[..., mask].sum(-1),
        "joint": joint,
        "ci": ci,
        "effect": effect,
        "bounds": bounds,
        "flips": flips,
        "trainGain": training,
        "replace": replace,
        "safe": safe,
        "practical": practical,
        "internal": internal,
        **gates,
    }


def report():
    return {
        "run": 9327,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9268, 9310, 9323, 9324, 9325, 9326)],
        "seed": SEED,
        "layout": "Backbone-specific totals and context intervals for hz-zz, hh-hz, zh-zz, hh-zh, interaction, hz minus readers 6, 8 and 9, and contaminated hz-hh.",
    }, grade(m.read(9323), m.read(9326), [m.read(9324), m.read(9325)])


if __name__ == "__main__":
    m.io.save(m.file(9327, "score"), *report())
