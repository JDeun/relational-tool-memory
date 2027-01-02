"""R9075. Learn two scalar projections from past traces, freeze unseen reports."""

import importlib

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "4f18d4712149345002b54dc4e0f74a50a10f556a"
NAMES = ("data", "extra", "qwen", "policy", "score", "verify")
ARMS = (
    "erased",
    "internal",
    "simple",
    "lateMatched",
    "earlyDirect",
    "lateDirect",
    "jointDirect",
)


def file(n, label):
    if n not in range(9075, 9081) or label != NAMES[n - 9075]:
        raise ValueError("Unknown stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytenantflip-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9075]), PINS[n])


def order():
    return np.random.default_rng(907501).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(np.int64)


def fit(x, y):
    if (
        x.ndim != 2
        or y.shape != (len(x), 2)
        or len(x) == 0
        or not all(np.isfinite(v).all() for v in (x, y))
    ):
        raise ValueError("Expected finite features, truth and base scores")
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-9] = 1.0
    z = (x - mu) / sd
    b = y.mean(0)
    w = z.T @ np.linalg.solve(z @ z.T + 0.1 * x.shape[1] * np.eye(len(z)), y - b)
    return mu, sd, w, b


def training(modules):
    x = []
    y = []
    for key, n in (("centerbank", 9033), ("reroute", 9057), ("anchorvote", 9066)):
        m = modules[key]
        raw = m.read(n)
        x.append(raw["states"].astype(float))
        y.append(np.stack([2 * m.labels() - 1, raw["scores"][0, 0]], -1))
    feats = np.concatenate(x)
    targets = np.concatenate(y)
    params = [
        fit(feats[i::2].reshape(384, -1), targets[i::2].reshape(384, 2)) for i in (0, 1)
    ]
    return {
        key: np.stack(items)
        for key, items in zip(
            ("loc", "sd", "slopes", "bias"), zip(*params, strict=True), strict=True
        )
    }


def report():
    from rtm_repair_memodaytenantflip_first import ROWS as first
    from rtm_repair_memodaytenantflip_second import ROWS as second

    modules = {}
    history = set()
    sources = []
    for key, n in (
        ("valve", 8894),
        ("thin", 8913),
        ("anchorread", 8927),
        ("newexit", 8948),
        ("pairedhint", 8955),
        ("packed", 9007),
        ("centerbank", 9031),
        ("reroute", 9055),
        ("anchorvote", 9064),
    ):
        m = importlib.import_module("rtm_repair_memoday" + key + "_data")
        modules[key] = m
        previous = m.read(n)
        for v in previous.values():
            if v.dtype.kind == "U":
                history.update(v.flat)
        sources.append(PINS[n])
    text = modules["reroute"].build(first + second, history)
    text["reports"] = np.asarray(first + second).reshape(64, 8)[
        np.arange(64)[:, None], 2 + order()
    ]
    return {
        "run": 9075,
        "registration": REG,
        "seed": 907501,
        "sources": sources + [PINS[n] for n in (9033, 9057, 9066)],
        "layout": "New bouldering and rink policies. Two language-specific pre-block regressions on prior reports only. Original prompts and two reference sentences reserved, not passed to the reader.",
    }, text | training(modules) | {k: previous[k] for k in ("mean", "scale", "coef")}


if __name__ == "__main__":
    io.save(file(9075, "data"), *report())
