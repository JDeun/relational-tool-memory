"""R5482. Causal sign history of updates vs elapsed time on archived R5264."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_reinforcement as prev

cache = prev.cache
REG = "0cf73515d29acb514317d315ba4d4b243d3aa7b5"
LOCK = "67951c1929ba37b977869ffe0ce1ad6a417feb94873bf025a6bbf64aa3003ca0"
DEST = cache.ROOT / "rtm-autoresearch-5482-confirmation-temporal.json"
STATES = ("unknown", "flip", "realign", "stable")
MODES = ("durationState", "duration", "state", "durationAge")
Z = np.arange(32)
GROUPS = (4 * (Z // 16) + Z % 4, Z // 16, Z % 4, Z // 4)


def states(d, indices):
    h, b, k = indices
    if d.ndim != 2 or d.shape[1] != len(k) or not np.isfinite(d).all():
        raise ValueError("Invalid directions")
    order = np.lexsort((k, b, h))
    seq = np.stack([h, b])[:, order]
    same = (seq[:, 1:] == seq[:, :-1]).all(0)
    if ((np.diff(k[order]) == 0) & same).any():
        raise ValueError("Duplicate request")
    out = np.zeros_like(d, dtype=int)
    for signs, row in zip(d, out, strict=True):
        nz = order[signs[order] != 0]
        if len(nz) < 2:
            continue
        linked = (h[nz[1:]] == h[nz[:-1]]) & (b[nz[1:]] == b[nz[:-1]])
        flip = linked & ((signs[nz[1:]] > 0) != (signs[nz[:-1]] > 0))
        row[nz[1:]] = np.where(
            linked, np.where(flip, 1, np.where(np.r_[False, flip[:-1]], 2, 3)), 0
        )
    return out


def bins(data, labels):
    lag = data["lag"]
    base = 16 * (data["log"] > 0) + 4 * np.digitize(lag, [1, 3, 8])
    for j, r, res, p, d, _, w in prev.paths(data, labels):
        yield j, r, res, p, d, base + states(d, data["index"]), w


def moments(data, labels):
    result = np.zeros((2, 3, 32, 3))
    for j, r, res, _, d, z, w in bins(data, labels):
        scale = w.sum(0) / 4
        for l, x in enumerate((d * d, d * res, np.ones_like(d))):
            result[j, r, :, l] += np.bincount(
                z.ravel(), (scale * x).ravel(), minlength=32
            )
    return result


def fold(stats, i):
    if len(stats) != 4 or i not in range(4):
        raise ValueError("Missing panel")
    sample = np.delete(stats, i, axis=0).sum(0)
    if not np.isfinite(sample).all() or (sample[..., 0] < 0).any():
        raise ValueError("Invalid moments")

    def weight(group):
        ab = np.stack(
            [sample[..., group == k, :].sum(-2) for k in np.unique(group)], -2
        )
        return np.clip((ab[..., 1] + 0.05) / (ab[..., 0] + 0.05), 0, 2)[..., group]

    return np.stack([weight(g) for g in GROUPS], -2)


def evaluate(data, labels, alpha):
    h, _, k = data["index"]
    masks = labels["windows"][:, h, k]
    selectors = np.concatenate(
        [np.arange(8)[:, None] == h // 32, *(masks & (h // 128 == e) for e in range(2))]
    ).astype(float)
    total = np.zeros((2, 2, 3, 20, 4))
    for j, r, res, p, d, z, w in bins(data, labels):
        gain = prev.gains(p, res, alpha[j, r][:, z] * d)[0]
        total[:, j, r] += selectors @ np.einsum("umn,lmn->unl", w, gain)
    return total


def report(root):
    assert sha256(prev.DEST.read_bytes()).hexdigest() == LOCK
    old = json.loads(prev.DEST.read_text())
    assert sha256(cache.DEST.read_bytes()).hexdigest() == old["manifest"]
    meta = json.loads(cache.DEST.read_text())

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
    values = np.stack(
        [
            [evaluate(load(f"paths{i}-{t}"), labs[i], alpha[i]) for t in range(2)]
            for i in range(4)
        ]
    )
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
    errors = {
        key: float(np.max(abs(a[..., 1] - np.asarray(old[key])[..., 1])))
        for key, a in [("blocks", blocks), ("guards", guards), ("harm", harm)]
    }
    errors["alpha"] = float(
        abs(alpha[..., 1, ::16] - np.asarray(old["alpha"])[..., 1, ::12]).max()
    )
    assert max(errors.values()) < 1e-12
    exposures = stats[..., 2].sum(0).reshape(2, 3, -1, 4).sum(-2)
    fraction = exposures / exposures.sum(-1, keepdims=True)
    stateAlpha = alpha[:, :, :, 0].reshape(4, 2, 3, -1, 4).mean((0, 3))
    refs = np.stack(
        [
            *means[:, 0, 1:].T,
            means[:, 1, 0],
            means[:, 2, 0],
            np.full(2, meta["target"]),
        ],
        -1,
    )
    diff = means[:, 0, 0, None] - refs
    return {
        "run": 5482,
        "registration": REG,
        "source": "R5264 reused",
        "prior": LOCK,
        "states": STATES,
        "modes": MODES,
        "arms": meta["arms"],
        "readouts": meta["readouts"],
        "windows": meta["windows"],
        "errors": errors,
        "counts": counts.tolist(),
        "blocks": blocks.tolist(),
        "means": means.tolist(),
        "harm": harm.tolist(),
        "guards": guards.tolist(),
        "alpha": alpha.tolist(),
        "stateAlpha": stateAlpha.tolist(),
        "fraction": fraction.tolist(),
        "byEnvironment": guards[:, :, :, :, 0].mean((1, 2)).tolist(),
        "groups": np.stack(GROUPS).tolist(),
        "axes": {
            "blocks": old["axes"]["blocks"],
            "guards": old["axes"]["guards"],
            "means": old["axes"]["means"],
            "alpha": "excludedPanel backbone readout mode (16*short+4*age+state)",
            "fraction": "backbone readout state",
            "stateAlpha": "backbone readout state",
        },
        "vs": [*MODES[1:], "off", "direct2", "target"],
        "difference": diff.tolist(),
        "pass": bool((diff > 0).all() and not harm[:, 0, 0].any()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    doc = report(parser.parse_args().root)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
