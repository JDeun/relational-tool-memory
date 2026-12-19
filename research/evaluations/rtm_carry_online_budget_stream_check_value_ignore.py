"""R5397. Is a smaller loss from extra checks mistaken for a positive return?"""

import json

import numpy as np
import rtm_carry_online_budget_stream_check_value_slope as slope
import torch

REG = "f48b1b033776b387b042948c2b51add65f303d44"
LOCK = "413d4bdb2c7378d964c7116cc16fcdb8bd1118e197f5269504d97f222fa2fd94"
parent, fit, base = slope.parent, slope.fit, slope.base
NAMES = ("ignore", "reduced", "localGap", "opposite", "coin", "gap", "first")


def actions(reduced, gap, low):
    if (
        reduced.shape != gap.shape
        or low.shape != gap.shape
        or low.dtype != bool
        or not (((gap >= 0) & (gap <= 1) & (reduced >= 0) & (reduced <= 1)).all())
    ):
        raise ValueError("Invalid paired actions")
    left = np.stack(
        [
            reduced,
            reduced,
            np.where(low, gap, reduced),
            np.where(low, 1 - reduced, reduced),
            np.where(low, 0.5, reduced),
            gap,
            reduced,
        ],
        -1,
    )
    paid = np.stack([left, 1 - left], -1)
    np.testing.assert_array_equal(paid.sum(-1), 1)
    apply = paid.copy()
    apply[..., 0, :] *= (~low)[..., None]
    apply[..., -1, :] = 0
    return paid, apply


def measure(y, w, keys):
    low = keys == 0
    paid, apply = actions(w[..., 0], w[..., 2], low)
    np.testing.assert_array_equal(paid[..., 0, :], paid[..., 1, :])

    def combine(x, weights):
        paired = np.stack([x[..., ::2], x[..., 1::2]], -1)
        return np.einsum("tgknaq,tumgknq->tguma", weights, paired) / (128 * 32 * 64)

    total = combine(y, apply)
    local = apply * low[..., None, None]
    pos = combine(np.maximum(y, 0), local)
    neg = combine(np.minimum(y, 0), local)
    gain = pos + neg
    delta = total[..., 1] - total[..., 2]
    parts = np.stack([pos[..., 1] - pos[..., 2], neg[..., 1] - neg[..., 2]], -1)
    err = max(
        float(abs(delta - parts.sum(-1)).max()),
        float(abs(total[..., :5] - total[..., :1] - gain[..., :5]).max()),
        float(abs(gain[..., 2] - gain[..., 5]).max()),
        float(abs(gain[..., 4] - (gain[..., 1] + gain[..., 3]) / 2).max()),
    )
    assert err < 1e-12, err
    return total, gain, parts, low.sum((2, 3)), err


def report():
    read = fit.score.bounds.read
    older = read(
        fit.f.ROOT / "rtm-autoresearch-5394-stream-check-value-score.json", parent.LOCK
    )
    old = read(fit.f.ROOT / "rtm-autoresearch-5396-stream-check-value-slope.json", LOCK)
    paths = read(base.DEST, parent.uncertainty.LOCK)
    assert fit.f.pred.sha(fit.DEST) == parent.test.PACK
    with np.load(fit.DEST) as z:
        model = parent.CheckValue(z["coefficients"])
        coef = z["coefficients"][4, fit.REDUCED]
    assert old["threshold"] == -coef[1] / coef[2]
    blocks = {key: [] for key in old["blocks"]}
    local, parts, counts = [], [], []
    err = 0.0
    for i, y in enumerate(np.array(paths["pathGain"])):
        values, h, b = fit.batch(False, i)
        raw = model(*values).numpy()
        w, keys = slope.scores(raw[..., 5], values[2].numpy(), raw[..., 0], coef)
        total, g, terms, n, e = measure(y[:, :, :, h, b], w, keys)
        local.append(g)
        parts.append(terms)
        counts.append(n)
        err = max(err, e)
        for t, name in enumerate(paths["schedules"]):
            for j, env in enumerate(paths["environments"]):
                key = env + "/" + name + "/initial"
                blocks[key].append(total[t, 4 * j : 4 * j + 4])
    for key, seq in blocks.items():
        x = np.concatenate(seq)
        blocks[key] = x
        for ref, idx, cols in (
            (older, [48, 60, 72], [1, 5, 6]),
            (old, [0, 1, 2], [1, 2, 5]),
        ):
            err = max(
                err,
                float(abs(x[..., cols] - np.array(ref["blocks"][key])[..., idx]).max()),
            )
    assert err < 1e-12, err
    summary = fit.prior.summarize(blocks, NAMES)
    assert (
        sum(len(v) for row in summary["results"].values() for v in row.values()) == 96
    )
    counts = np.stack(counts)
    assert counts.sum() == old["counts"][0]
    share = float(counts.mean() / (128 * 16))
    return {
        "run": 5397,
        "registration": REG,
        "sources": [LOCK, parent.LOCK, parent.uncertainty.LOCK, parent.test.PACK],
        "methods": NAMES,
        "arms": paths["arms"],
        "share": share,
        "error": err,
        "exploratory": True,
        "mean": np.stack(list(blocks.values())).mean((0, 1, 2)).tolist(),
        "conditional": (np.mean(local, axis=(0, 1, 2, 3)) / share).tolist(),
        "parts": ["morePositive", "lessNegative"],
        "counts": counts.tolist(),
        "decomposition": np.stack(parts).tolist(),
        "local": np.stack(local).tolist(),
        "blocks": {k: v.tolist() for k, v in blocks.items()},
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
