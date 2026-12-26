"""R5493. Expected Brier gain under two duration hypotheses, without gate fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_trust as prev

src, source, cache = prev.src, prev.source, prev.cache
REG = "9a4d8f5d0578fbb28dd74ce7db95b9b901043424"
LOCK = "7be007b0415ad673e2ca032d056690cdec2446b76b76ab1af1805b93dbd34b58"
DEST = source.ROOT / "rtm-autoresearch-5493-confirmation-robust.json"
POLICIES = (
    "both",
    "either",
    "long",
    "short",
    "equal",
    "posterior",
    "always",
    "projection",
)
NAMES = prev.NAMES[:4]


def expected(p, q, s):
    return (q - p) * (2 * s - p - q)


def policy(p, q, u, v, log):
    if not all(np.isfinite(a).all() for a in (p, q, u, v, log)):
        raise ValueError("Nonfinite forecast")
    a, b = expected(p, q, u), expected(p, q, v)
    weight = np.exp(-np.logaddexp(0.0, -log))
    both = (a >= 0) & (b >= 0)
    either = (a >= 0) | (b >= 0)
    active = np.stack(
        [
            both,
            either,
            a >= 0,
            b >= 0,
            a + b >= 0,
            (1 - weight) * a + weight * b >= 0,
            np.ones_like(both),
        ]
    )
    worst = np.where(q >= p, np.minimum(u, v), np.maximum(u, v))
    proj = np.clip(worst, np.minimum(p, q), np.maximum(p, q))
    diff = np.concatenate([active * (q - p), (proj - p)[None]])
    return (
        diff,
        np.concatenate([active, ((proj != p) | (q == p))[None]]),
        either & ~both,
    )


def evaluate(d, labels, q, values, t):
    h, b, k = d["index"]
    u, v = values[:, 1, t][:, h, b, k]
    p = d["first"]
    np.testing.assert_allclose(values[0, 0, t, h, b, k], p, rtol=0, atol=1e-10)
    selectors = src.side.groups(d, labels)
    y = labels["y"][h, k].astype(float)
    cur = prev.previous(d)
    out = np.zeros((2, 20, 4, 8))
    counts = np.zeros((4, 8, 4))
    disagreements = np.zeros((4, 2, 3))
    for s, j in np.ndindex(5, 4):
        w = d["mass"][s].transpose(0, 2, 1) * (d["weight"] / 5)
        avg = w.sum(0)
        delta, active, split = policy(p, q[s, j], u, v, d["log"])
        gains = delta * (2 * (y - p) - delta)
        out[:, :, j] += selectors @ np.einsum("urn,prn->unp", w, gains)
        counts[j, :, 0] += avg.sum()
        counts[j, :, 1] += np.einsum("rn,prn->p", avg, ~active)
        counts[j, :, 2] += avg[:, cur].sum()
        counts[j, :, 3] += np.einsum(
            "rn,prn->p", avg[:, cur], ~active[:, :, cur - 1] & active[:, :, cur]
        )
        for e in range(2):
            mask = h // 128 == e
            disagreements[j, e] += [
                avg[:, mask].sum(),
                (avg * split)[:, mask].sum(),
                (avg * split * gains[6])[:, mask].sum(),
            ]
    return out, counts, disagreements


def report(root, folder):
    assert source.sha(prev.DEST) == LOCK
    prior = json.loads(prev.DEST.read_text())
    meta, _, _, labs, load = src.side.dataset(root)
    out = np.zeros((4, 2, 2, 20, 4, 8))
    freq = np.zeros((4, 8, 4))
    split = np.zeros((4, 2, 3))
    for i in range(4):
        with source.read(f"{5251 + i}-variance-duration") as z:
            assert z["error"] < 1e-10 and max(z["prefix"]) < 1e-10
            values = z["values"]
        for t in range(2):
            q = cache.read(folder, prior["manifest"], f"trust{i}-{t}.npz")["q"]
            out[i, t], a, b = evaluate(load(i, t), labs[i], q, values, t)
            freq += a
            split += b
        print(i, flush=True)
    den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    blocks = out[..., :8, :, :].reshape(4, 2, 2, 2, 4, 4, 8).transpose(
        0, 3, 1, 2, 4, 5, 6
    ) / (32 * 64)
    guards = (
        out[..., 8:, :, :].sum(0).reshape(2, 2, 2, 6, 4, 8).transpose(2, 0, 1, 3, 4, 5)
        / den[:, None, None, :, None, None]
    )
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    means = blocks.mean((0, 1, 2, 3, 4))
    env = blocks.mean((0, 2, 3, 4))
    errors = {
        k: float(abs(new[..., 6] - np.asarray(prior[k])[..., :4, 2]).max())
        for k, new in [("blocks", blocks), ("guards", guards), ("harm", harm)]
    }
    assert max(errors.values()) < 1e-12
    contrib = split[..., 2] / (4 * 4 * 128 * 64)
    np.testing.assert_allclose(
        contrib.T, env[:, :, 1] - env[:, :, 0], rtol=0, atol=1e-12
    )
    checks = [6, 2, 3, 5, 7]
    diff = (
        means[0, 0] - np.r_[means[0, checks], means[1:, 0], means[3, 6], meta["target"]]
    )
    return {
        "run": 5493,
        "registration": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "names": NAMES,
        "policies": POLICIES,
        "windows": meta["windows"],
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "harm": harm.tolist(),
        "means": means.tolist(),
        "byEnvironment": env.tolist(),
        "counts": freq.tolist(),
        "split": split.tolist(),
        "errors": errors,
        "disagreement": (split[..., 1] / split[..., 0]).tolist(),
        "contributions": contrib.tolist(),
        "ignored": (freq[:, :, 1] / freq[:, :, 0]).tolist(),
        "return": (freq[:, :, 3] / freq[:, :, 2]).tolist(),
        "axes": {
            **{k: prior["axes"][k] for k in ["blocks", "guards", "means"]},
            "counts": "name policy (total,ignored,transitions,return)",
            "split": "name environment (weight,disagreement weight,disagreement gain sum)",
            "contributions": "name environment",
        },
        "vs": [*[POLICIES[j] for j in checks], *NAMES[1:], "direct2Always", "target"],
        "difference": diff.tolist(),
        "pass": bool((diff > 0).all() and not harm[0, 0]),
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
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
