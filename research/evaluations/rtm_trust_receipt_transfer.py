"""R1509–1510. Transfer functions fitted only on the opposite time panel."""

import argparse
import gzip
from pathlib import Path

import numpy as np
import rtm_trust_receipt_partition as part
import torch

m = part.m
err = m.err
KEYS = (
    "horizon",
    "off",
    "horizon_bilinear",
    "horizon_permuted",
    "horizon_episode",
    "horizon_relation",
)


def fit(data, group, steps=128):
    r, p, q, _ = data
    ix, b, c = m.terms(*data)
    idx, parts = part.rank(ix, group)
    n, l, _, _ = b.shape
    w = np.full((n, l + 1), 1 / (l + 1))
    avg = 0.0
    for i in range(steps):
        f, _, _ = part.response(w, idx, parts, b, c)
        _, flip, _ = m.worst(f * (b - f * c))
        avg = avg + (f - avg) / (i + 1)
        eta = 2 / (i + 3)
        w *= 1 - eta
        w[np.arange(n), flip] += eta
    curves = {}
    for j in np.unique(group):
        good = (group == j) & (q != p[:, :, None])
        if not good.any():
            continue
        x, take, back = np.unique(r[good], return_index=True, return_inverse=True)
        y = avg[good][take]
        np.testing.assert_array_equal(y[back.ravel()], avg[good])
        assert (np.diff(y) >= -1e-14).all()
        curves[int(j)] = (x, y)
    return curves


def predict(curves, group, r, p, q):
    w = np.zeros_like(r, dtype=float)
    for j, (x, y) in curves.items():
        ix = group == j
        w[ix] = np.interp(r[ix], x, y)
    assert np.all((w >= 0) & (w <= 1))
    return p[:, :, None] + w * (q - p[:, :, None])


def inputs(raw, k, sl):
    a = raw["policies"][k]
    r, _, _ = m.adaptive.evidence(raw["mass"], a, raw["flags"])
    q = err.branches(raw, a)

    def select(v):
        return v.reshape(16, 16, *v.shape[1:])[sl]

    r, p, q = map(select, (r, raw["base"], q))
    g = part.groups(raw, k, sl, p, q)["joint"]
    return r, p, q, {"joint": g, "single": np.zeros_like(g)}


def transfer(raw, k, train, labels, steps=128):
    test = slice(8, 16) if train == slice(0, 8) else slice(0, 8)
    assert train in (slice(0, 8), slice(8, 16)) and labels.shape == (8, 16, 64)
    r, p, q, groups = inputs(raw, k, train)
    r2, p2, q2, groups2 = inputs(raw, k, test)
    out = {}
    counts = {}
    for name, g in groups.items():
        curves = fit((r, p, q, labels), g, steps)
        out[name] = predict(curves, groups2[name], r2, p2, q2)
        counts[name] = {str(j): len(v[0]) for j, v in curves.items()}
    out["adaptive"] = p2[:, :, None] + m.adaptive.weight(r2, 1 / 16) * (
        q2 - p2[:, :, None]
    )
    return out, counts


def forecasts(raw, labels):
    assert "labels" not in raw
    result = {}
    counts = {}
    for k in KEYS:
        both, counts[k] = [], {}
        for name in ("shifted", "usual"):
            train = err.PANELS[name]
            preds, counts[k][name] = transfer(raw, k, train, labels[train].copy())
            both.append(preds)
        for method in both[0]:
            result[k + "." + method] = np.concatenate(
                [p[method] for p in both]
            ).reshape(256, 2, 64)
    return result, counts


def score(raw, preds, counts):
    y = raw["labels"]
    arms = {
        key: (
            ((p - y[:, None, :]) ** 2).mean(-1),
            raw["policies"][key.split(".")[0]][:, 1],
        )
        for key, p in preds.items()
    }
    base = ((raw["base"] - y) ** 2).mean(1)
    none = (np.column_stack((base, base)), np.zeros(len(y), int))
    draws = err.trial.trial.grade.draws()
    masks = {k: err.placement(32, k) for k in (1, 2)}

    def compare(a, b):
        return m.adaptive.gains(a, b, masks, draws, True)

    baseline = {k: compare(a, none) for k, a in arms.items()}
    refs = {
        k: compare(arms["horizon.joint"], a)
        for k, a in arms.items()
        if k != "horizon.joint" and (k.startswith("horizon.") or k.endswith(".joint"))
    }
    assert len(refs) == 7
    passed = {k: m.adaptive.recommend(v) for k, v in baseline.items()}
    return {
        "runs": [1509, 1510],
        "basis": err.LOCK,
        "newTargets": 0,
        "knots": counts,
        "vsNone": baseline,
        "matched": refs,
        "recommend": passed,
        "support": passed["horizon.joint"]
        and all(map(m.adaptive.recommend, refs.values())),
        "predictionHash": err.trial.digest({k: v.tolist() for k, v in preds.items()}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    parser.add_argument("save", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    raw = err.inputs(args.basis)
    labels = raw.pop("labels")
    preds, counts = forecasts(raw, labels.reshape(16, 16, 64))
    with (
        args.save.open("wb") as handle,
        gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as stream,
    ):
        np.save(stream, np.stack([preds[k] for k in sorted(preds)]), allow_pickle=False)
    raw["labels"] = labels
    report = score(raw, preds, counts)
    report["order"] = sorted(preds)
    err.trial.b.decoder.print_report(report)
