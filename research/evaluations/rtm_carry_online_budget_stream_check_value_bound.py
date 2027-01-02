"""R5395. Hindsight bounds for every agreement-preserving allocation mixture."""

import json

import numpy as np
import rtm_carry_online_budget_stream_check_value as fit
import rtm_carry_online_budget_stream_check_value_score as test
import rtm_carry_online_budget_stream_horizon_bound as base
import rtm_carry_online_budget_stream_horizon_uncertainty as uncertainty
import torch

from research.runtime.rtm_check_value import CheckValue

REG = "ddc0f4f4b29cf155916782e301ca06db8dc28c6a"
LOCK = "4ddea94bced801b33ad9e0b7173f18700cf08b4ef7686bc20528d1e87b770795"
METHODS = (*fit.NAMES, "internalAndGap", "reducedAndGap", "allRanks", "free")


def upper(scores, y):
    if (
        scores.shape[-1] != 6
        or scores.shape[-2] % 2
        or scores.shape[:-1] != y.shape[:-1]
        or not (np.isfinite(scores).all() and np.isfinite(y).all())
    ):
        raise ValueError("Unaligned pairs")
    s = np.sign(scores[..., ::2, :] - scores[..., 1::2, :])
    l, r = y[..., ::2, :], y[..., 1::2, :]
    w = (1 + s) * 0.5
    achieved = w[..., None, :] * l[..., None] + (1 - w[..., None, :]) * r[..., None]
    best = np.maximum(l, r)
    bounds = []
    masks = []
    for a in (s[..., [0, 5]], s[..., [4, 5]], s):
        left = (a == 1).all(-1)
        right = (a == -1).all(-1)
        fixed = left | right
        bounds.append(np.where(left[..., None], l, np.where(right[..., None], r, best)))
        masks.append(fixed)
    assert (masks[0] | ~masks[2]).all() and (masks[1] | ~masks[2]).all()
    assert (bounds[2] >= bounds[0]).all() and (bounds[2] >= bounds[1]).all()
    assert (bounds[0][..., None] >= achieved[..., [0, 5]] - 1e-14).all()
    assert (bounds[1][..., None] >= achieved[..., [4, 5]] - 1e-14).all()
    assert (bounds[2][..., None] >= achieved - 1e-14).all()
    return np.concatenate([achieved, np.stack([*bounds, best], -1)], -1), np.stack(
        masks, -1
    )


def report():
    read = fit.score.bounds.read
    before = read(base.DEST, uncertainty.LOCK)
    old = read(fit.f.ROOT / "rtm-autoresearch-5394-stream-check-value-score.json", LOCK)
    assert tuple(old["methods"]) == test.NAMES and before["arms"] == old["arms"]
    assert fit.f.pred.sha(fit.DEST) == test.PACK
    with np.load(fit.DEST) as z:
        model = CheckValue(z["coefficients"])
    blocks, masks = [], []
    error = 0.0
    for i, total in enumerate(np.array(before["pathGain"])):
        values, h, b = fit.batch(False, i)
        scores = model(*values).numpy()
        y = np.moveaxis(total.mean(1)[:, :, h, b], 1, -1)
        gain, fixed = upper(scores, y)
        avg = gain.mean((2, 3)) / 128
        blocks.append(avg)
        masks.append(fixed.mean((2, 3)))
        for t, name in enumerate(before["schedules"]):
            for e, env in enumerate(before["environments"]):
                key = env + "/" + name + "/initial"
                target = np.array(old["blocks"][key])[
                    4 * i : 4 * i + 4, ..., :72:12
                ].mean(1)
                error = max(
                    error, float(abs(target - avg[t, 4 * e : 4 * e + 4, :, :6]).max())
                )
    blocks = np.stack(blocks)
    assert blocks.shape == (4, 2, 8, 2, 10)
    error = max(
        error, float(abs(blocks[..., -1] - np.array(before["blocks"])[..., -1]).max())
    )
    assert error < 1e-12, error
    mean = blocks.mean((0, 1, 2))
    return {
        "run": 5395,
        "registration": REG,
        "sources": [test.PACK, uncertainty.LOCK, LOCK],
        "methods": METHODS,
        "blocks": blocks.tolist(),
        "arms": before["arms"],
        "target": before["target"],
        "error": error,
        "mean": mean.tolist(),
        "hindsight": True,
        "fixed": np.stack(masks).tolist(),
        "excluded": (
            mean[:, 6:9] < np.array(before["target"])[:, None] - 1e-12
        ).tolist(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
