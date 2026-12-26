"""R9321. Preserve per-backbone outcomes and resample whole contexts."""

import numpy as np
import rtm_repair_memodayfreshpair_data as m
from rtm_repair_memodayfocuspair_score import grade as original


def paired_difference(deltas, draw):
    samples = deltas[..., draw].sum(-1)
    return np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=-1), 0, -1)


def partner_flips(index, signs, pred):
    # Index each occurrence by selected report, preserving both partners.
    by_source = np.where(
        signs[None, None, None, :1, :, None] > 0, pred[:, :, :, :2], pred[:, :, :, ::-1]
    )
    endpoint = by_source.swapaxes(3, 4).swapaxes(-1, -2).reshape(2, 2, 2, 64, 8)
    order = np.argsort(index.reshape(64, 8), axis=1)
    ordered = np.take_along_axis(endpoint, order[None, None, None], axis=-1)
    return (ordered[..., ::2] != ordered[..., 1::2]).sum((-2, -1))


def grade(bank, policy, panels):
    signs = policy["direction"]
    labels = m.focus.labels(bank["index"])
    target = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    pred = policy["pred"]
    good = pred == target
    mask = labels[..., 0] != labels[..., 1]
    by = good[:, :, 0].reshape(2, 2, 11, 2, 16, 16).sum((3, 5))
    draw = np.random.default_rng(927201).integers(16, size=(4096, 16))
    ci = paired_difference(by[:, :, :1] - by, draw)
    contrast = by[:, 1, :1] - by[:, 0, [0, 6, 7, 8, 9]]
    change = contrast.sum(-1)
    change_ci = paired_difference(contrast, draw)
    clean = pred[:, :, 0]
    flips = partner_flips(bank["index"], signs[0], clean[:, :, [0, 10]])
    hits = good.sum((4, 5, 6))
    agree = good[..., ~mask].sum((-2, -1))
    flags = []
    for i, name in enumerate(m.MODELS):
        train = m.training(name)
        for j in range(2):
            old = {
                "direction": signs,
                "scores": policy["scores"][i, j, :, :10],
                "pred": pred[i, j, :, :10],
            }
            flags.append(original(old, labels, train, panels[i]))
    gates = {
        key: np.array([x[key] for x in flags]).reshape(2, 2)
        for key in ("stable", "useful", "focused", "direct", "candidate")
    }
    gates["stable"] &= (policy["scores"][:, :, 0] == policy["scores"][:, :, 2]).all(
        (2, 3, 4, 5)
    )
    for flag in ("useful", "focused", "direct", "candidate"):
        gates[flag] &= gates["stable"]
    replace = (
        gates["stable"]
        & (hits[:, :, 0, 10] - hits[:, :, 0, 0] >= -4)
        & (ci[:, :, 10, 1] <= 4)
        & (flips[:, :, 1] == 0)
    )
    improve = (
        gates["stable"].all(1)
        & (change[:, 0] >= 8)
        & (change_ci[:, 0, 0] > 0)
        & (agree[:, 1, 0, 0] - agree[:, 0, 0, 0] >= -4)
    )
    superior = (
        improve
        & gates["candidate"][:, 1]
        & (change[:, 1:] >= 8).all(1)
        & (change_ci[:, 1:, 0] > 0).all(1)
    )
    return {
        "hits": hits,
        "agree": agree,
        "conflict": hits - agree,
        "both": good.all(4)[..., mask].sum(-1),
        "different": (pred[..., 0, :, :] != pred[..., 1, :, :])[..., mask].sum(-1),
        "joint": good.reshape(2, 2, 3, 11, 2, 16, 2, 2, 4)
        .all((4, 6))
        .sum((-3, -2, -1)),
        "ci": ci,
        "change": change.astype(float),
        "changeCI": change_ci,
        "flips": flips,
        "replace": replace,
        "improve": improve,
        "superior": superior,
        "bothModels": np.asarray(superior.all()),
        **gates,
    }


def report():
    return {
        "run": 9321,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9268, 9310, 9316, 9318, 9319, 9320)],
        "seed": 927201,
        "layout": "Qwen and Gemma independently. Change vs original shared and four original direct controls. Replacement uses z with frozen shared coefficients. Partner flips count 256 unique report addresses.",
    }, grade(m.read(9316), m.read(9320), [m.read(9318), m.read(9319)])


if __name__ == "__main__":
    m.io.save(m.file(9321, "score"), *report())
