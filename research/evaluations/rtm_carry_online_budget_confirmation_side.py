"""R5483. Separate reversals in the current update from a change of initial side."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_temporal as temporal

prev = temporal.prev
cache = prev.cache
REG = "2497897a2fc999c8682b4781af64185cdad55ad8"
LOCK = "c32ce39c36291bf52fd99b5ae25f3dd9b0efac79a2db37a58c775c1fa1c7f4ac"
DEST = cache.ROOT / "rtm-autoresearch-5483-confirmation-side.json"
MODES = (
    "raw",
    "aligned",
    "separate",
    "rawDuration",
    "alignedDuration",
    "separateDuration",
)


def features(index, p, d):
    side = np.sign(p - 0.5).astype(int)
    h, b, k = index
    raw = temporal.states(d, index)
    aligned = temporal.states(d * side, index)
    separate = temporal.states(d, (h, 3 * b.astype(int) + side, k))
    changed = np.zeros_like(raw, dtype=bool)
    order = np.lexsort((k, b, h))
    for x, row in zip(d, changed, strict=True):
        valid = order[x[order] != 0]
        a, c = valid[:-1], valid[1:]
        row[c] = (h[a] == h[c]) & (b[a] == b[c]) & (side[a] * side[c] < 0)
    return np.stack([raw, aligned, separate]), changed


def bins(data, labels, check=False):
    for j, r, res, p, d, _, w in prev.paths(data, labels):
        state, changed = features(data["index"], p, d)
        if check:
            # Swapping both binary classes maps an exact difference d to -d.
            other, change = features(data["index"], 1 - p, -d)
            np.testing.assert_array_equal(other, state)
            np.testing.assert_array_equal(change, changed)
        z = np.concatenate([state, state + 4 * (data["log"] > 0)])
        yield j, r, res, p, d, z, w, changed


def moments(data, labels):
    m = np.zeros((2, 3, 6, 8, 2))
    counts = np.zeros((2, 3, 2, 2))
    for j, r, res, _, d, z, w, changed in bins(data, labels, True):
        scale = w.sum(0) / 4
        for l, x in enumerate((d * d, d * res)):
            val = (scale * x).ravel()
            for n, group in enumerate(z):
                m[j, r, n, :, l] += np.bincount(group.ravel(), val, minlength=8)
        for l, mask in enumerate([z[0] == 1, z[0] >= 2]):
            counts[j, r, l] += [scale[mask].sum(), scale[mask & changed].sum()]
    return m, counts


def fold(stats, i):
    if i not in range(4) or len(stats) != 4:
        raise ValueError("Invalid folds")
    train = np.delete(stats, i, 0).sum(0)
    if not np.isfinite(train).all() or (train[..., 0] < 0).any():
        raise ValueError("Bad training moments")
    return np.clip((train[..., 1] + 0.05) / (train[..., 0] + 0.05), 0, 2)


def groups(data, labels):
    h, _, k = data["index"]
    masks = labels["windows"][:, h, k]
    return np.concatenate(
        [np.arange(8)[:, None] == h // 32, *(masks & (h // 128 == e) for e in range(2))]
    ).astype(float)


def evaluate(data, labels, alpha):
    sels = groups(data, labels)
    total = np.zeros((2, 2, 3, 20, len(MODES)))
    for j, r, res, p, d, z, w, _ in bins(data, labels):
        weight = alpha[j, r][np.arange(len(MODES))[:, None, None], z]
        gain = prev.gains(p, res, weight * d)[0]
        total[:, j, r] += sels @ np.einsum("umn,lmn->unl", w, gain)
    return total


def dataset(root):
    assert sha256(temporal.DEST.read_bytes()).hexdigest() == LOCK
    old = json.loads(temporal.DEST.read_text())
    assert sha256(prev.DEST.read_bytes()).hexdigest() == old["prior"]
    base = json.loads(prev.DEST.read_text())
    assert sha256(cache.DEST.read_bytes()).hexdigest() == base["manifest"]
    meta = json.loads(cache.DEST.read_text())

    def load(name):
        return cache.read(root, meta["manifest"], name + ".npz")

    labs = [load(f"labels{i}") for i in range(4)]
    return meta, old, base, labs, lambda i, t: load(f"paths{i}-{t}")


def summarize(values, labs):
    counts = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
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
    return {
        "counts": counts,
        "blocks": blocks,
        "guards": guards,
        "harm": harm,
        "means": means,
        "byEnvironment": guards[:, :, :, :, 0].mean((1, 2)),
    }


def report(root):
    meta, old, base, labs, load = dataset(root)
    stats = np.zeros((4, 2, 3, 6, 8, 2))
    counts = np.zeros((2, 3, 2, 2))
    for i, t in np.ndindex(4, 2):
        m, n = moments(load(i, t), labs[i])
        stats[i] += m
        counts += n
    alpha = np.stack([fold(stats, i) for i in range(4)])
    values = np.stack(
        [[evaluate(load(i, t), labs[i], alpha[i]) for t in range(2)] for i in range(4)]
    )
    out = summarize(values, labs)
    errors = {
        k: float(abs(out[k][..., [0, 3]] - np.asarray(old[k])[..., [2, 0]]).max())
        for k in ("blocks", "guards", "harm")
    }
    assert max(errors.values()) < 1e-12
    means = out["means"]
    refs = np.stack(
        [
            *means[:, 0, :2].T,
            np.asarray(base["means"])[:, 0, 0],
            means[:, 1, 2],
            means[:, 2, 2],
            np.full(2, meta["target"]),
        ],
        -1,
    )
    diff = means[:, 0, 2, None] - refs
    return {
        "run": 5483,
        "registration": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "states": temporal.STATES,
        "modes": MODES,
        "arms": meta["arms"],
        "readouts": meta["readouts"],
        "windows": meta["windows"],
        "errors": errors,
        **{k: v.tolist() for k, v in out.items()},
        "alpha": alpha.tolist(),
        "sideCounts": counts.tolist(),
        "switch": (counts[..., 1] / counts[..., 0]).tolist(),
        "axes": {
            **{k: old["axes"][k] for k in ("blocks", "guards", "means")},
            "alpha": "excludedPanel backbone readout mode (4*short+state or state)",
            "sideCounts": "backbone readout (flip, nonflip) (total, switched)",
        },
        "vs": ["raw", "aligned", "single", "offSeparate", "direct2Separate", "target"],
        "difference": diff.tolist(),
        "pass": bool((diff > 0).all() and not out["harm"][:, 0, 2].any()),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    doc = report(parser.parse_args().root)
    cache.write(DEST, doc)
    print(np.asarray(doc["means"]) * 1e6, doc["pass"])
