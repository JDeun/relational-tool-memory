"""R5494. Isolate the short prior's first forecast and its extra reply."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_robust as prior

src, source, cache = prior.src, prior.source, prior.cache
REG = "99ca401ba62713f8c89d228415485f30084b439e"
LOCK = "932549ce04937850f2b3eb6a0ce178ffb38ff3719b2dd92a213b90a9f3a90b27"
DEST = source.ROOT / "rtm-autoresearch-5494-confirmation-centered.json"
MODES = ("original", "recenter", "shortFirst", "long")


def inputs(p, u, b, v):
    if not all(np.isfinite(z).all() for z in (p, u, b, v)):
        raise ValueError("Nonfinite forecast")
    return np.stack([v, np.clip(p + (v - b), 0, 1), b, u])


def partition(p, q, u, v, alt):
    common = prior.expected(p, q, u) >= 0
    before = common != (prior.expected(p, q, v) >= 0)
    after = common != (prior.expected(p, q, alt) >= 0)
    return 2 * before.astype(int) + after


def evaluate(d, lab, q, values, t):
    total = []
    freq = []
    h, b, k = d["index"]
    p = d["first"]
    u = values[0, 1, t, h, b, k]
    old = values[1, 1, t, h, b, k]
    alternatives = inputs(p, u, values[1, 0, t, h, b, k], old)
    for alt in alternatives:
        new = values.copy()
        new[1, 1, t, h, b, k] = alt
        out, counts, _ = prior.evaluate(d, lab, q, new, t)
        total.append(out)
        freq.append(counts)
    y = lab["y"][h, k].astype(float)
    parts = np.zeros((4, 2, 4, 2))
    for s, j in np.ndindex(5, 4):
        x = q[s, j]
        w = d["mass"][s].sum(0).T * (d["weight"] / 5)
        cell = partition(p, x, u, old, alternatives[1]) + 4 * (h // 128)
        gain = (x - p) * (2 * y - p - x)
        for n, a in enumerate((w, w * gain)):
            parts[j, :, :, n] += np.bincount(
                cell.ravel(), a.ravel(), minlength=8
            ).reshape(2, 4)
    return np.stack(total, axis=2), np.stack(freq), parts


def report(root, folder):
    assert source.sha(prior.DEST) == LOCK and source.sha(prior.prev.DEST) == prior.LOCK
    old = json.loads(prior.DEST.read_text())
    hashes = json.loads(prior.prev.DEST.read_text())["manifest"]
    meta, _, _, labs, load = src.side.dataset(root)
    out = np.zeros((4, 2, 2, 20, 4, 4, 8))
    freq = np.zeros((4, 4, 8, 4))
    parts = np.zeros((4, 2, 4, 2))
    for i in range(4):
        with source.read(f"{5251 + i}-variance-duration") as z:
            values = z["values"]
        for t in range(2):
            q = cache.read(folder, hashes, f"trust{i}-{t}.npz")["q"]
            out[i, t], f, b = evaluate(load(i, t), labs[i], q, values, t)
            freq += f
            parts += b
        print(i, flush=True)
    den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    blocks = out[..., :8, :, :, :].reshape(4, 2, 2, 2, 4, 4, 4, 8).transpose(
        0, 3, 1, 2, 4, 5, 6, 7
    ) / (32 * 64)
    guards = (
        out[..., 8:, :, :, :]
        .sum(0)
        .reshape(2, 2, 2, 6, 4, 4, 8)
        .transpose(2, 0, 1, 3, 4, 5, 6)
        / den[:, None, None, :, None, None, None]
    )
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    means = blocks.mean((0, 1, 2, 3, 4))
    env = blocks.mean((0, 2, 3, 4))
    errors = {
        k: float(abs(a[..., 0, :, :] - np.asarray(old[k])).max())
        for k, a in [("blocks", blocks), ("guards", guards), ("harm", harm)]
    }
    assert max(errors.values()) < 1e-12
    contrib = parts[..., 1] / (4 * 4 * 128 * 64)
    share = parts[..., 0] / parts[..., 0].sum(-1, keepdims=True)
    np.testing.assert_allclose(contrib.sum(2).T, env[:, 0, :, 6], atol=1e-12, rtol=0)
    for k, cells in enumerate(((2, 3), (1, 3))):
        np.testing.assert_allclose(
            contrib[:, :, cells].sum(-1).T,
            env[:, k, :, 1] - env[:, k, :, 0],
            atol=1e-12,
            rtol=0,
        )
    np.testing.assert_allclose(means[3, :, 0], means[0, :, 2], atol=1e-12, rtol=0)
    diff = (
        means[1, 0, 0]
        - np.r_[
            means[[0, 2, 3], 0, 0],
            means[0, 0, 6],
            means[1, 1:, 0],
            means[0, 3, 6],
            meta["target"],
        ]
    )
    return {
        "run": 5494,
        "registration": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "names": prior.NAMES,
        "policies": prior.POLICIES,
        "modes": MODES,
        "windows": meta["windows"],
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "harm": harm.tolist(),
        "means": means.tolist(),
        "byEnvironment": env.tolist(),
        "counts": freq.tolist(),
        "parts": parts.tolist(),
        "errors": errors,
        "share": share.tolist(),
        "contributions": contrib.tolist(),
        "ignored": (freq[:, :, :, 1] / freq[:, :, :, 0]).tolist(),
        "return": (freq[:, :, :, 3] / freq[:, :, :, 2]).tolist(),
        "axes": {
            "blocks": "panel environment schedule error family mode name policy",
            "guards": "environment schedule error window mode name policy",
            "means": "mode name policy",
            "parts": "name environment (2*oldDisagreement+newDisagreement) (weight,gainSum)",
        },
        "vs": [
            "original",
            "shortFirst",
            "long",
            "always",
            *prior.NAMES[1:],
            "direct2Always",
            "target",
        ],
        "difference": diff.tolist(),
        "pass": bool((diff > 0).all() and not harm[1, 0, 0]),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    doc = report(args.root, args.folder)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"])[:, :, 0] * 1e6, doc["pass"])
