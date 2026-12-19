"""R5393. Learn paired check value only from archived training outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_stream_archive as archive
import rtm_carry_online_budget_stream_horizon_score as score
import torch

from research.runtime.rtm_check_value import FEATURES, CheckValue, inputs
from research.runtime.rtm_order_interval import OrderInterval

REG = "8407dc7b0fd370ebdfa77eef31a43fa52323d72b"
routes, refit, f = score.routes, archive.refit, archive.f
prior = refit.prior
DEST = f.ROOT / "rtm-autoresearch-5393-stream-check-value.npz"
NAMES = ("internal", "common", "direct", "other", "reduced", "gap")
REDUCED = [0, 1, 5]


class Rewards:
    def __init__(self, d):
        self.models = [
            [OrderInterval(d["models"][a]["foldPoints"][i]) for a in d["arms"]]
            for i in range(4)
        ]
        self.total = np.zeros((4, 2, 2, 4, 256, 9))
        self.seen = np.zeros((4, 2, 5), int)

    def __call__(
        self, i, t, seed, obs, ctx, variants, y, masks, weight, tables, params
    ):
        if t == seed == 0:
            path = f.ROOT / f"rtm-autoresearch-{5332 + i}-duration-evidence.npz"
            assert f.pred.sha(path) == archive.EVIDENCE[i]
            with np.load(path) as z:
                self.log = z["logRatio"][1]
        self.seen[i, t, seed] += 1
        h, b, q = obs[0]
        first = obs[3][:, 8]
        odds = torch.from_numpy(first + obs[4]).expand(3, -1)
        use = torch.from_numpy(self.log[t, h, b, q] > 0)
        preds = np.stack(
            [
                model(ctx, torch.from_numpy(z), odds, use).numpy()
                for model, z in zip(self.models[i], variants, strict=True)
            ]
        )
        gain = (first - y) ** 2 - (preds - y) ** 2
        for e, env in enumerate(refit.risk.ENVS):
            valid = h // 128 == e
            idx = h[valid] - 128 * e, b[valid]
            ix = 9 * h[valid] + b[valid]
            data = tables[env + "/" + f.SCHEDULES[t] + "/initial"][1]
            p, m = prior.base.decisions(
                data, *params, seed, slice(i * 128, (i + 1) * 128)
            )
            for u, rate in enumerate(prior.base.RATES):
                w = prior.mass(p[1], m[1], rate)[idx].T
                for j, yhat in enumerate(np.einsum("jrn,rn->jn", gain[:, :, valid], w)):
                    self.total[i, t, u, j] += (
                        np.bincount(ix, yhat, minlength=256 * 9).reshape(256, 9) / 5
                    )


def collect():
    d = score.bounds.read(
        f.ROOT / "rtm-autoresearch-5384-stream-interval-fit.json", score.LOCK
    )
    assert tuple(d["arms"]) == NAMES[:4]
    r = Rewards(d)
    out = refit.report(collect=r)
    assert (r.seen == 1).all() and d["train"] == out["train"]
    raw = (json.dumps(out, sort_keys=True, allow_nan=False) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == score.prev.matched.LOCK
    weighted = r.total * refit.load()[:, 1, :, None, None]
    means = weighted.reshape(4, 2, 2, 4, 2, 128, 9).sum((0, 5, 6)).transpose(
        2, 3, 0, 1
    ) / (4 * 128 * 64)
    target = np.stack(
        [
            np.asarray(x["held"])[0, ..., 0, x["index"]]
            for x in (d["models"][a] for a in d["arms"])
        ]
    )
    err = float(abs(means - target).max())
    assert err < 1e-12, err
    return r.total.mean(2), means, err


def batch(train, i):
    v, sixth, h, b, _ = routes.load_inputs(train, i)
    a, c = torch.from_numpy(v).unbind()
    H = torch.from_numpy(62 - sixth.astype(float)).expand_as(a)
    return (a, c, H), h, b


def ridge(x, y):
    if (
        x.ndim != 2
        or y.ndim != 2
        or len(x) != len(y)
        or not len(x)
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("Invalid difference data")
    scale = np.sqrt((x * x).mean(0))
    scale[scale == 0] = 1
    z = x / scale
    w = np.linalg.solve(z.T @ z / len(z) + 0.1 * np.eye(z.shape[1]), z.T @ y / len(z))
    residual = z.T @ (z @ w - y) / len(z) + 0.1 * w
    assert abs(residual).max() < 1e-11
    return (w.T / scale), scale


def differences(a):
    return (a[..., ::2, :] - a[..., 1::2, :]).reshape(-1, a.shape[-1])


def fit(gains):
    data = []
    for i in range(4):
        values, h, b = batch(True, i)
        x = inputs(*values).numpy()
        y = np.moveaxis(gains[i][:, :, h, b], 1, -1)
        assert x.shape[:-1] == y.shape[:-1]
        data.append((differences(x), differences(y)))
    x, y = (np.concatenate(a) for a in zip(*data))
    assert x.shape == (4 * 2 * 8 * 128 * 16, 9)
    weights = np.zeros((6, 9))
    weights[:4], scale = ridge(x, y)
    r, _ = ridge(x[:, REDUCED], y[:, :1])
    weights[4, REDUCED] = r[0]
    weights[5, 0] = 1
    return weights, scale


def apply(model, i):
    values, h, b = batch(False, i)
    raw = model(*values).numpy()
    scores = np.moveaxis(raw, -1, 1)
    w = routes.fb.pairs.allocation(scores)
    swapped = routes.fb.pairs.allocation(scores[..., ::-1])[..., ::-1]
    np.testing.assert_array_equal(w, swapped)
    np.testing.assert_array_equal(w[..., ::2] + w[..., 1::2], 1.0)
    diff = abs(w[..., ::2] - w[:, 5:6, ..., ::2])
    d, H = scores[:, 5:6], values[2].numpy()[:, None]
    weak = (d <= d[..., np.arange(32) ^ 1]) & (H <= H[..., np.arange(32) ^ 1])
    strict = (d < d[..., np.arange(32) ^ 1]) | (H < H[..., np.arange(32) ^ 1])
    inferior = w * (weak & strict)
    rates = np.stack([diff.mean((-1, -2)), 2 * inferior.mean((-1, -2))], -1)
    ix = (9 * h + b).ravel()
    weights = np.array(
        [
            [
                np.bincount(ix, a.ravel(), minlength=256 * 9).reshape(256, 9) / 128
                for a in t
            ]
            for t in w
        ]
    )
    np.testing.assert_array_equal(weights.reshape(2, 6, 8, -1).sum(-1), 16)
    return weights, rates


def report():
    assert f.pred.sha(routes.DEST) == score.PACK
    gains, means, err = collect()
    w, scale = fit(gains)
    model = CheckValue(w)
    weights, rates = map(np.array, zip(*(apply(model, i) for i in range(4))))
    with np.load(routes.DEST) as pack:
        np.testing.assert_array_equal(weights[:, :, 5], pack["testWeights"][:, :, 1])
    return {
        "run": 5393,
        "registration": REG,
        "sources": [score.PACK, score.LOCK, score.prev.matched.LOCK],
        "methods": NAMES,
        "features": FEATURES,
        "penalty": 0.1,
        "scale": scale,
        "coefficients": w,
        "reward": gains,
        "means": means,
        "error": err,
        "testWeights": weights,
        "stats": rates,
        "metrics": ["changed", "dominated"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    data = report()
    with args.output.open("xb") as out:
        np.savez_compressed(out, **data)
    print(f.pred.sha(args.output))
