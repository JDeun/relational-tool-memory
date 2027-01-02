"""Prequential failure forecasts on disjoint public Westermo session samples."""

import json
import sys

import numpy as np
from night_gate import fit, predict
from night_timeline import BOUNDARY, HASH, load_sessions, timeline

SEEDS = {"a": 488101001, "b": 488201001}
MODES = ("inside", "late", "refit", "off", "reverse")
SOURCES = (
    "global",
    "identity",
    "fortnight",
    "test_release",
    "machine",
    "test",
    "state",
)


def design(x):
    p, n, d = x.transpose(2, 0, 1)
    z = np.clip(np.log(p / (1 - p)), -10, 10) / 5
    return np.column_stack(
        [np.ones(len(x)), z, np.log1p(n) / 8, np.log1p(d) / 6, np.ptp(z, axis=1)]
    )


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -40, 40)))


def regress(X, y, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    m, v = w.copy(), w.copy()
    step = 0
    for _ in range(3):
        order = rng.permutation(len(y))
        for j in range(0, len(y), 256):
            pos = order[j : j + 256]
            a = X[pos]
            g = (sigmoid(a @ w) - y[pos]) @ a / len(pos)
            step += 1
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w -= 0.01 * m / (1 - 0.9**step) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return w.tolist()


def copy_gate(x, params):
    # Independent expansion into feature-wise sums, using exported coefficients.
    w = {k: np.asarray(v) for k, v in params["weights"].items()}
    p = x[:, :, 0]
    z = np.clip(np.log(p / (1 - p)), -10, 10) / 5
    age = np.log1p(x[:, :, 2]) / 6
    pre = w["bias"] + w["identity"][:, None] * w["local"][3]
    out = (
        pre
        + z[:, :, None] * w["local"][0]
        + (np.log1p(x[:, :, 1]) / 8)[:, :, None] * w["local"][1]
        + age[:, :, None] * w["local"][2]
    )
    for j, f in enumerate(
        [
            z - z[:, 0:1],
            z - z[:, 1:2],
            z.max(1, keepdims=True) - z.min(1, keepdims=True),
            age - age[:, 1:2],
        ]
    ):
        out += f[..., None] * w["read"][j]
    a = np.exp(np.sum(np.tanh(out) * w["out"], axis=2))
    return np.sum(a * p, axis=1) / a.sum(1)


def forecasts(x, context, states):
    est = {
        m: predict(x, states[m if m in ("late", "refit") else "inside"], m)
        for m in MODES
    }
    est["external"] = copy_gate(x, states["inside"])
    assert np.max(np.abs(est["external"] - est["inside"])) < 1e-12
    est["regression"] = sigmoid(design(x) @ np.asarray(states["logistic"]))
    for j, name in enumerate(SOURCES):
        est[name] = x[:, j, 0]
    est["mean"] = x[:, :, 0].mean(axis=1)
    est["last"] = np.array(
        [
            x[i, 0, 0] if bit is None else float(bit)
            for i, (_, bit) in enumerate(context)
        ]
    )
    est["always_pass"] = np.zeros(len(x))
    return {m: v.round(10).tolist() for m, v in est.items()}


def train(xs, ys, seed):
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    states = {m: fit(x, y, seed, m) for m in ("inside", "late", "refit")}
    states["logistic"] = regress(design(x), y, seed)
    return states, len(x), int(y.sum())


def trial(sessions, seed):
    xs, ys = [], []
    states = None
    raw = []
    for s, x, c, y in timeline(sessions):
        if s.start < BOUNDARY:
            valid = (y == 0) | (y == 1)
            xs.append(x[valid])
            ys.append(y[valid])
            continue
        if states is None:
            states, count, fail = train(xs, ys, seed)
            xs.clear()
            ys.clear()
        predictions = forecasts(x, c, states)
        raw.append(
            {
                "sid": s.sid,
                "start": s.start,
                "context": c,
                "p": predictions,
                "y": y.tolist(),
            }
        )
    assert states and raw
    return {
        "seed": seed,
        "states": states,
        "trained": count,
        "train_fail": fail,
        "sessions": raw,
    }


def main(tag, path):
    sessions, stats = load_sessions(path, tag)
    result = trial(sessions, SEEDS[tag])
    result.update(
        dataset=HASH,
        stats=stats,
        source="Per Erik Strandberg, Westermo test results v1.0, CC BY 4.0. Sampled, reordered and scored. See docs/nightly-history.md",
    )
    print(json.dumps(result, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
