"""R5396. Is a negative length slope needed for the reduced selector?"""

import json

import numpy as np
import rtm_carry_online_budget_stream_check_value_bound as parent
import torch

REG = "d43341284429ea0338e28742fda9d6158a007c1f"
fit, base = parent.fit, parent.base
NAMES = ("reduced", "clipped", "gap", "noLength", "noInteraction", "full")
GROUPS = ("bothLow", "oneLow", "bothHigh")


def scores(d, h, full, coef):
    a, b, c = coef
    if not (
        a > 0
        and b < 0
        and c > 0
        and d.shape == h.shape == full.shape
        and d.shape[-1] % 2 == 0
    ):
        raise ValueError("Expected a sign change and aligned pairs")
    slope = b + c * d
    low = d < (-b / c)
    assert np.array_equal(low, slope < 0)
    keys = 2 - low[..., ::2].astype(int) - low[..., 1::2].astype(int)
    z = np.stack(
        [
            a * d + slope * h,
            a * d + np.maximum(0, slope) * h,
            d,
            a * d + c * d * h,
            a * d + b * h,
            full,
        ],
        -1,
    )
    left, right = z[..., ::2, :], z[..., 1::2, :]
    w = (left > right) + 0.5 * (left == right)
    np.testing.assert_array_equal(w[..., 0][keys == 2], w[..., 1][keys == 2])
    np.testing.assert_array_equal(w[..., 1][keys == 0], w[..., 2][keys == 0])
    return w, keys


def measure(y, w, keys):
    a, b = y[..., ::2], y[..., 1::2]

    def aggregate(s):
        return np.einsum("tgkna,tumgkn->tguma", s, a - b) / (128 * 32 * 64)

    total = aggregate(w) + b.sum((-1, -2)).transpose(0, 3, 1, 2)[..., None] / (
        128 * 32 * 64
    )
    diff = w[..., :1] - w
    terms = np.stack([aggregate(diff * (keys == k)[..., None]) for k in range(3)], -1)
    freq = np.stack(
        [(abs(diff) * (keys == k)[..., None]).mean((2, 3)) for k in range(3)], -1
    )
    error = float(abs(total[..., :1] - total - terms.sum(-1)).max())
    assert error < 1e-12, error
    return total, terms, freq, error


def report():
    read = fit.score.bounds.read
    old = read(
        fit.f.ROOT / "rtm-autoresearch-5394-stream-check-value-score.json", parent.LOCK
    )
    paths = read(base.DEST, parent.uncertainty.LOCK)
    assert fit.f.pred.sha(fit.DEST) == parent.test.PACK
    with np.load(fit.DEST) as z:
        model = parent.CheckValue(z["coefficients"])
        coef = z["coefficients"][4, fit.REDUCED]
    blocks = {key: [] for key in old["blocks"]}
    all_terms = []
    all_freq = []
    counts = []
    err = 0.0
    for i, y in enumerate(np.array(paths["pathGain"])):
        values, h, b = fit.batch(False, i)
        raw = model(*values).numpy()
        w, keys = scores(raw[..., 5], values[2].numpy(), raw[..., 0], coef)
        np.testing.assert_array_equal(
            w[..., 0], fit.routes.fb.pairs.allocation(raw[..., 4])[..., ::2]
        )
        total, terms, freq, error = measure(y[:, :, :, h, b], w, keys)
        err = max(err, error)
        all_terms.append(terms)
        all_freq.append(freq)
        counts.append(np.bincount(keys.ravel(), minlength=3))
        for t, name in enumerate(paths["schedules"]):
            for e, env in enumerate(paths["environments"]):
                key = env + "/" + name + "/initial"
                blocks[key].append(total[t, 4 * e : 4 * e + 4])
    for key, seq in blocks.items():
        x = np.concatenate(seq)
        blocks[key] = x
        target = np.array(old["blocks"][key])[..., [48, 60, 0]]
        err = max(err, float(abs(x[..., [0, 2, 5]] - target).max()))
    assert err < 1e-12, err
    summary = fit.prior.summarize(blocks, NAMES)
    assert (
        sum(len(v) for row in summary["results"].values() for v in row.values()) == 80
    )
    terms = np.stack(all_terms)
    freq = np.stack(all_freq)
    mean = np.stack(list(blocks.values())).mean((0, 1, 2))
    delta = terms.mean((0, 1, 2, 3))
    return {
        "run": 5396,
        "registration": REG,
        "sources": [parent.LOCK, parent.uncertainty.LOCK, parent.test.PACK],
        "methods": NAMES,
        "arms": paths["arms"],
        "groups": GROUPS,
        "threshold": float(-coef[1] / coef[2]),
        "counts": np.sum(counts, axis=0).tolist(),
        "mean": mean.tolist(),
        "terms": terms.tolist(),
        "change": freq.tolist(),
        "contribution": delta.tolist(),
        "error": err,
        "exploratory": True,
        "blocks": {k: v.tolist() for k, v in blocks.items()},
        **summary,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
