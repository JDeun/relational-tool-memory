"""R5495. Use duration evidence only where aligning priors resolves disagreement."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_centered as prior

src, source, cache = prior.src, prior.source, prior.cache
REG = "acdba67c807193c3ac14fdd4bcb79cdbf905c52c"
LOCK = "d906621ecdd66d6b47b24e1e21c32ca808c0638f95b7e182a8ae9119e3f91b00"
DEST = source.ROOT / "rtm-autoresearch-5495-confirmation-threshold.json"
POLICIES = (
    "conditional",
    "long",
    "short",
    "zero",
    "all",
    "always",
    "trained",
    "oracle",
)
THRESHOLD = float(np.log(9))


def best(log, changes):
    if (
        len(log) != len(changes)
        or log.ndim != 1
        or not np.isfinite(log).all()
        or not np.isfinite(changes).all()
    ):
        raise ValueError("Invalid scores")
    levels, idx = np.unique(-log, return_inverse=True)
    totals = np.bincount(idx.ravel(), weights=changes, minlength=len(levels))
    curve = np.r_[0.0, np.cumsum(totals)]
    pos = int(curve.argmax())
    return (None if pos == 0 else float(-levels[pos - 1])), float(curve[pos])


def fit(records, exclude):
    train = [r for i, group in enumerate(records) if i != exclude for r in group]
    log = np.concatenate([r[0] for r in train])
    change = np.concatenate([r[2][:, :, :, 2].sum(0) for r in train])
    return [best(log, v) for v in change.T]


def signal(d, labels, q, values, t):
    h, b, k = d["index"]
    p = d["first"]
    u = values[0, 1, t, h, b, k]
    v = values[1, 1, t, h, b, k]
    alt = prior.inputs(p, u, values[1, 0, t, h, b, k], v)[1]
    y = labels["y"][h, k].astype(float)
    total = np.zeros((2, len(h), 4, 4))
    for s, j in np.ndindex(5, 4):
        x = q[s, j]
        a = prior.prior.expected(p, x, u) >= 0
        z = prior.prior.expected(p, x, v) >= 0
        choose = prior.partition(p, x, u, v, alt) == 2
        w = d["mass"][s].transpose(0, 2, 1) * (d["weight"] / 5)
        g = (x - p) * (2 * y - p - x)
        decisions = np.stack([a, z, (z.astype(float) - a) * choose, np.ones_like(g)])
        total[:, :, j] += np.einsum("urn,prn->unp", w * g, decisions)
    return d["log"], src.side.groups(d, labels), total


def evaluate(record, trained, oracle):
    log, groups, a = record

    def switch(cuts):
        return np.stack(
            [np.zeros_like(log, bool) if v[0] is None else log >= v[0] for v in cuts],
            axis=-1,
        )

    long, short, delta, always = a.transpose(3, 0, 1, 2)
    signal = log[:, None] >= THRESHOLD
    policies = np.stack(
        [
            long + signal * delta,
            long,
            short,
            long + (log[:, None] >= 0) * delta,
            np.where(signal, short, long),
            always,
            long + switch(trained) * delta,
            long + switch(oracle) * delta,
        ],
        axis=-1,
    )
    return np.einsum("gn,unmp->ugmp", groups, policies)


def report(root, folder):
    assert source.sha(prior.DEST) == LOCK and source.sha(prior.prior.DEST) == prior.LOCK
    assert source.sha(prior.prior.prev.DEST) == prior.prior.LOCK
    hashes = json.loads(prior.prior.prev.DEST.read_text())["manifest"]
    old = json.loads(prior.prior.DEST.read_text())
    meta, _, _, labs, load = src.side.dataset(root)
    records = []
    for i in range(4):
        with source.read(f"{5251 + i}-variance-duration") as z:
            values = z["values"]
        records.append(
            [
                signal(
                    load(i, t),
                    labs[i],
                    cache.read(folder, hashes, f"trust{i}-{t}.npz")["q"],
                    values,
                    t,
                )
                for t in range(2)
            ]
        )
    oracle = fit(records, None)
    trained = [fit(records, i) for i in range(4)]
    out = np.stack(
        [
            [evaluate(r, trained[i], oracle) for r in data]
            for i, data in enumerate(records)
        ]
    )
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
        k: float(abs(a[..., [1, 2, 5]] - np.asarray(old[k])[..., [2, 3, 6]]).max())
        for k, a in [("blocks", blocks), ("guards", guards), ("harm", harm)]
    }
    assert max(errors.values()) < 1e-12
    np.testing.assert_allclose(
        means[:, 7] - means[:, 1],
        np.array([r[1] for r in oracle]) / (4 * 4 * 256 * 64),
        atol=1e-12,
        rtol=0,
    )
    assert (means[:, 7] + 1e-12 >= means[:, [0, 1, 3]].max(1)).all()
    diff = means[0, 0] - np.r_[means[0, 1:6], means[1:, 0], means[3, 5], meta["target"]]
    return {
        "run": 5495,
        "registration": REG,
        "prior": LOCK,
        "source": "R5264 reused",
        "names": prior.prior.NAMES,
        "policies": POLICIES,
        "windows": meta["windows"],
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "harm": harm.tolist(),
        "means": means.tolist(),
        "byEnvironment": env.tolist(),
        "threshold": THRESHOLD,
        "trained": trained,
        "oracle": oracle,
        "errors": errors,
        "axes": {k: old["axes"][k] for k in ("blocks", "guards", "means")},
        "vs": [*POLICIES[1:6], *prior.prior.NAMES[1:], "direct2Always", "target"],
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
