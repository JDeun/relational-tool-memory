"""R5481. Cross-fitted bounded amplification on historical paths only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_paths as cache

MODES = (
    "single",
    "duration",
    "cells",
    "durationCells",
    "always",
    "shortOnly",
    "soft",
    "cappedSingle",
)
DEST = cache.ROOT / "rtm-autoresearch-5481-confirmation-reinforcement.json"


def fold(stats, i):
    if i not in range(4) or stats.shape[0] != 4 or stats.shape[-2:] != (24, 2):
        raise ValueError("Invalid panels")
    train = np.delete(stats, i, axis=0).sum(0)
    if not np.isfinite(train).all() or (train[..., 0] < 0).any():
        raise ValueError("Invalid statistics")
    z = np.arange(24)

    def weight(group):
        ab = np.stack([train[..., group == k, :].sum(-2) for k in np.unique(group)], -2)
        values = np.clip((ab[..., 1] + 0.05) / (ab[..., 0] + 0.05), 0, 2)
        return values[..., group]

    single = weight(z * 0)
    soft = weight(z % 12)
    return np.stack(
        [
            single,
            weight(z // 12),
            soft,
            weight(z),
            np.ones_like(single),
            np.where(z < 12, 1, np.minimum(soft, 1)),
            np.minimum(soft, 1),
            np.minimum(single, 1),
        ],
        -2,
    )


def paths(data, labels):
    h, _, k = data["index"]
    y = labels["y"][h, k].astype(float)
    p = data["first"]
    age = (data["lag"] >= 3).astype(int) + (data["lag"] >= 8)
    offset = 4 * age + 12 * (data["log"] > 0)
    for j, s, r in np.ndindex(2, 5, 3):
        q = data["pred"][j, s, :, r]
        d = q - p
        z = offset + 2 * (abs(d) >= 0.01) + (abs(q - 0.5) > abs(p - 0.5))
        w = data["mass"][s].transpose(0, 2, 1) * (data["weight"] / 5)
        yield j, r, y - p, p, d, z, w


def moments(data, labels):
    result = np.zeros((2, 3, 24, 2))
    for j, r, residual, _, d, z, w in paths(data, labels):
        # Each schedule and error rate has weight 1/4.
        wd = w.sum(0) * d / 4
        for l, x in enumerate((d, residual)):
            result[j, r, :, l] += np.bincount(z.ravel(), (wd * x).ravel(), minlength=24)
    return result


def gains(p, residual, delta):
    raw = p + delta
    limited = np.clip(raw, 0.0, 1.0) - p
    gain = limited * (2 * residual - limited)
    diff = gain - delta * (2 * residual - delta)
    if not np.isfinite(gain).all() or diff.min() < -1e-12:
        raise ValueError("Invalid clipping")
    return gain, diff, (raw < 0) | (raw > 1)


def estimate(data, labels, alpha):
    h, _, k = data["index"]
    masks = labels["windows"][:, h, k]
    groups = np.concatenate(
        [np.arange(8)[:, None] == h // 32, *(masks & (h // 128 == e) for e in range(2))]
    ).astype(float)
    totals = np.zeros((2, 2, 3, 20, len(MODES)))
    diag = np.zeros((2, 3, 3, len(MODES)))
    for j, r, residual, p, d, z, w in paths(data, labels):
        gain, diff, clip = gains(p, residual, alpha[j, r][:, z] * d)
        totals[:, j, r] += groups @ np.einsum("umn,lmn->unl", w, gain)
        diag[j, r, 0] += np.einsum("umn,lmn->l", w, diff)
        diag[j, r, 1] += np.einsum("umn,lmn->l", w, clip)
        diag[j, r, 2] += w.sum()
    return totals, diag


def report(root):
    meta = json.loads(cache.DEST.read_text())
    assert meta["registration"] == cache.REG and meta["previous"] == cache.PREV

    def load(name):
        return cache.read(root, meta["manifest"], name + ".npz")

    labs = [load(f"labels{i}") for i in range(4)]
    counts = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    stats = np.stack(
        [
            sum(moments(load(f"paths{i}-{t}"), labs[i]) for t in range(2))
            for i in range(4)
        ]
    )
    alpha = np.stack([fold(stats, i) for i in range(4)])
    values = np.zeros((4, 2, 2, 2, 3, 20, len(MODES)))
    diag = np.zeros((2, 3, 3, len(MODES)))
    for i, t in np.ndindex(4, 2):
        values[i, t], extras = estimate(load(f"paths{i}-{t}"), labs[i], alpha[i])
        diag += extras
    blocks = values[..., :8, :].reshape(4, 2, 2, 2, 3, 2, 4, -1).transpose(
        0, 5, 1, 2, 3, 6, 4, 7
    ) / (32 * 64)
    guards = (
        values[..., 8:, :]
        .sum(0)
        .reshape(2, 2, 2, 3, 2, 6, -1)
        .transpose(4, 0, 1, 2, 5, 3, 6)
        / counts[:, None, None, None, :, None, None]
    )
    harm = (guards[:, :, :, :, 1:] < -1e-12).sum((0, 1, 2, 4))
    means = blocks.mean((0, 1, 2, 3, 5))
    np.testing.assert_allclose(
        guards[:, :, :, :, 0].mean((0, 1, 2)), means, atol=1e-12, rtol=0
    )
    errors = {}
    for filename, lock, ours, theirs in [
        ("5478-confirmation-attenuation", meta["reference"], [4, 6, 7], [0, 1, 3]),
        ("5479-confirmation-duration-trust", cache.PREV, [4, 5, 6], [3, 0, 2]),
    ]:
        path = cache.ROOT / f"rtm-autoresearch-{filename}.json"
        assert sha256(path.read_bytes()).hexdigest() == lock
        ref = json.loads(path.read_text())
        for key, a in [("blocks", blocks), ("guards", guards), ("harm", harm)]:
            err = abs(a[..., ours] - np.asarray(ref[key])[..., theirs]).max()
            assert err < 1e-12, (key, err)
            errors[filename[:4] + key] = float(err)
    checks = np.stack(
        [
            means[:, 0, 4],
            means[:, 0, 5],
            means[:, 1, 0],
            means[:, 2, 0],
            np.full(2, meta["target"]),
        ],
        -1,
    )
    comparison = means[:, 0, 0, None] - checks
    benefit = diag[:, :, 0] / (4 * 256 * 64 * 2 * 2)
    return {
        "run": 5481,
        "registration": cache.REG,
        "source": "R5264 reused",
        "manifest": sha256(cache.DEST.read_bytes()).hexdigest(),
        "readouts": meta["readouts"],
        "arms": meta["arms"],
        "windows": meta["windows"],
        "modes": MODES,
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "harm": harm.tolist(),
        "means": means.tolist(),
        "byEnvironment": guards[:, :, :, :, 0].mean((1, 2)).tolist(),
        "counts": counts.tolist(),
        "alpha": alpha.tolist(),
        "clipFraction": (diag[:, :, 1] / diag[:, :, 2]).tolist(),
        "clipBenefit": benefit.tolist(),
        "beforeClip": (means - benefit).tolist(),
        "vs": ["always", "shortOnly", "offSingle", "direct2Single", "target"],
        "difference": comparison.tolist(),
        "errors": errors,
        "penalty": 0.05,
        "axes": {
            **ref["axes"],
            "alpha": "excludedPanel backbone readout mode cell",
            "clipFraction": "backbone readout mode among selected weighted paths",
        },
        "pass": bool((comparison > 0).all() and not harm[:, 0, 0].any()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    doc = report(parser.parse_args().root)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
