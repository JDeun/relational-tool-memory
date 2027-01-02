"""Audit action traces and conditional rewards separately from model execution."""

import base64
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

ROOT = Path("research/results/rtm-change-502")
N = 2048
TYPES = ("stable", "redraw", "rotate")
METHODS = (
    "joint",
    "mute",
    "reverse",
    "solo",
    "skip",
    "external",
    "mixture",
    "independent",
)
PLANS = ("now", "full", "info", "bonus")


def array(b, kind="u1"):
    return np.frombuffer(base64.b64decode(b, validate=True), dtype=kind)


def reconstruct(seed, n=N):
    def generator(stream):
        return np.random.default_rng([seed, stream])

    env = generator(8)
    p = env.uniform(0.08, 0.92, size=(3 * n, 3))
    replace = env.uniform(0.08, 0.92, size=n)
    changed = env.integers(3, size=n)
    stop = env.integers(25, 40, size=3 * n)
    t = p.copy()
    t[np.arange(n, 2 * n), changed] = replace
    t[2 * n :] = p[2 * n :][:, [2, 0, 1]]
    gen = generator(9)
    actions = generator(10).integers(3, size=(40, 3 * n))
    rows = np.arange(3 * n)
    history = []
    counts = np.zeros_like(p)
    age = np.zeros_like(p)
    for step, act in enumerate(actions):
        coins = gen.random(p.shape)
        true = np.where(step < stop, p[rows, act], t[rows, act])
        history.append(2 * act + (coins[rows, act] < true))
        counts *= 0.975
        counts[rows, act] += 1
        age += 1
        age[rows, act] = 0
    return (
        t,
        np.stack(history),
        gen.random((2, 3 * n, 3)) < t,
        0.27 / np.sqrt(1 + counts) + 0.12 * np.minimum(age / 18, 1),
    )


def score(p, a, second):
    i = np.arange(len(p))
    first = p[i, a]
    b0, b1 = second.T
    return first + (1 - first) * p[i, b0] + first * p[i, b1]


def assess(p, coin, bonus, log):
    n = len(p)
    ids = np.arange(n)
    q = array(log["q"], "<f8").reshape(n, 3)
    r = array(log["r"], "<f8").reshape(n, 3, 2, 3)
    for x in (q, r):
        assert np.all((x >= 0) & (x <= 1))
    weights = np.stack([1 - q, q], 2)
    second = r.argmax(axis=3)
    future = (weights * r.max(axis=3)).sum(axis=2)
    drift = (weights[:, :, :, None] * r).sum(axis=2).max(axis=2) - q.max(
        axis=1, keepdims=True
    )
    baseline = (weights[:, :, :, None] * r).sum(axis=2).max(axis=2)
    info = future - baseline
    assert info.min() > -1e-12
    assert (np.abs(info[second[:, :, 0] == second[:, :, 1]]) < 1e-11).all()
    scores = {
        "now": q,
        "bonus": q + bonus,
        "full": q + future,
        "info": q + np.maximum(info, 0),
    }
    out = {}
    expected = {}
    assert set(log["final"]) == set(PLANS)
    for name in PLANS:
        code = array(log["final"][name])
        assert code.shape == (n,) and code.max() < 36
        a = code // 12
        y = code // 6 % 2
        b = code % 6 // 2
        z = code % 2
        assert np.array_equal(y, coin[0, ids, a]) and np.array_equal(z, coin[1, ids, b])
        assert np.array_equal(a, scores[name].argmax(1))
        follow = second[ids, a]
        assert np.array_equal(b, follow[ids, y])
        value = score(p, a, follow)
        expected[name] = value
        gap = value - expected["now"]
        diff = a != q.argmax(1)
        assert np.all(gap[~diff] == 0.0)
        prior = p[ids, a]
        disagreement = follow[:, 0] != follow[:, 1]
        metric = {
            "first_changed": int(diff.sum()),
            "better": int((gap > 1e-12).sum()),
            "worse": int((gap < -1e-12).sum()),
            "gain_over_now": float(gap.mean()),
            "conditional": int(disagreement.sum()),
            "actual": int((y + z).sum()),
            "expected": float(value.mean()),
            "by_group": value.reshape(3, -1).mean(1).tolist(),
            "first": float(prior.mean()),
            "second": float((value - prior).mean()),
            "response_gap": float(np.abs(drift[ids, a]).mean()),
            "mean_info": float(info[ids, a].mean()),
            "pre_mse": float(((q - p) ** 2).mean()),
            "post_mse": float(
                (
                    ((r[ids, a] - p[:, None, :]) ** 2).mean(2)
                    * np.column_stack((1 - prior, prior))
                )
                .sum(1)
                .mean()
            ),
        }
        out[name] = metric
    return out, expected


def bootstrap(matrix, seed):
    # Use the same resampled path weights for the whole family of policies.
    blocks = matrix.reshape(3, -1, matrix.shape[1])
    gen = np.random.default_rng([seed, 11])
    count = blocks.shape[1]
    resamples = []
    for _ in range(40):
        acc = 0.0
        for block in blocks:
            draws = gen.integers(count, size=(100, count))
            ids = draws + np.arange(100)[:, None] * count
            w = np.bincount(ids.ravel(), minlength=100 * count).reshape(100, count)
            acc += w.astype(float) @ block
        resamples.append(acc / (3 * count))
    return np.quantile(np.vstack(resamples), [0.025, 0.975], axis=0)


def evaluate(rep):
    blob = (ROOT / f"value{rep + 1}.json.xz").read_bytes()
    data = json.loads(lzma.decompress(blob))
    seed = 502103001 + rep * 1000
    assert seed == data["seed"]
    p, hist, bits, bonus = reconstruct(seed)
    assert np.array_equal(hist.ravel(), array(data["prefix"]))
    logs = data["results"]
    assert set(logs) == set(METHODS) and logs["joint"] == logs["external"]
    assert logs["joint"]["q"] == logs["skip"]["q"]
    assert len(data["train"]["trace"]) == 224
    values = {}
    report = {}
    for mode in METHODS:
        report[mode], exp = assess(p, bits, bonus, logs[mode])
        for name, rows in exp.items():
            values[mode, name] = rows
    ref = values["joint", "info"]
    diffs = np.column_stack([ref - x for x in values.values()])
    low, high = bootstrap(diffs, seed)
    ok = True
    for j, (mode, name) in enumerate(values):
        delta = diffs[:, j]
        avg = float(delta.mean())
        worst = float((delta.sum() - delta.max()) / (len(delta) - 1))
        report[mode][name]["joint_info_advantage"] = {
            "mean": avg,
            "low": float(low[j]),
            "high": float(high[j]),
            "worst": worst,
        }
        if not (mode in ("joint", "external") and name == "info"):
            ok = ok and min(avg, worst) > 1e-12
    return {
        "seed": seed,
        "policy": report,
        "pass": ok,
        "forecast": report["joint"]["now"]["joint_info_advantage"]["mean"] > 0,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "prior": data["train"]["digest"],
    }


if __name__ == "__main__":
    data = [evaluate(i) for i in range(2)]
    assert data[0]["prior"] != data[1]["prior"]
    print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False))
