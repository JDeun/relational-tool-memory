"""R9144. Suppress common scores when the same report needs opposite actions."""

import importlib

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaypairedloss_normal as normal
import rtm_repair_memodayreflect_data as old
import rtm_repair_memodayreflect_linear as linear
from rtm_prefix_locks import PINS
from rtm_repair_memodayreroute_data import build

REG = "35e44c66c7d6c45c6737caea46741403c1cc7ebe"
NAMES = ("data", "qwen", "policy", "score", "verify")
ARMS = old.ARMS + ("originalInternal",)


def file(n, label):
    if n not in range(9144, 9149) or label != NAMES[n - 9144]:
        raise ValueError("Unknown common score stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypairedloss-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9144]), PINS[n])


def order():
    return np.random.default_rng(914401).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(int)


def experience():
    rng = np.random.default_rng(914402)
    codes = rng.choice(10**6, size=(32, 2), replace=False)
    rule = rng.integers(2, size=32)
    left = np.tile(codes[None], (2, 1, 1)).repeat(2, axis=1)
    chosen = rng.integers(2, size=(2, 32, 1)) ^ np.arange(2)
    right = np.stack(
        [
            codes[np.arange(32)[None, :, None], chosen],
            chosen ^ rule[None, :, None] ^ np.arange(2)[:, None, None],
        ],
        axis=-1,
    ).repeat(2, axis=1)
    bad = np.concatenate(
        [start + rng.choice(16, size=8, replace=False) for start in (0, 16)]
    )
    damaged = right.copy()
    damaged[:, np.column_stack([2 * bad, 2 * bad + 1]).ravel(), :, 1] ^= 1
    return {"left": left, "right": np.stack([right, damaged, right])}


def weighted(positive, negative, target, penalty):
    if (
        not np.isfinite(penalty)
        or penalty < 0
        or positive.shape != negative.shape
        or positive.shape[:2] != target.shape
        or not np.isin(target, [-1, 1]).all()
    ):
        raise ValueError("Invalid paired training data")
    rows = []
    for lang in (0, 1):
        y = target[lang::2].reshape(-1)
        a, b = (
            x[lang::2].reshape(len(y), -1).astype(float) for x in (positive, negative)
        )
        pooled = np.vstack([a, b])
        mean, scale = pooled.mean(0), pooled.std(0)
        scale[scale < 1e-9] = 1.0
        z1, z2 = np.split((pooled - mean) / scale, 2)
        x = np.vstack([(z1 - z2) * 0.5, (z1 + z2) * (0.5 * np.sqrt(penalty))])
        rhs = np.concatenate((y, np.zeros_like(y)))
        w = x.T @ np.linalg.solve(x @ x.T + (0.1 * x.shape[1]) * np.eye(len(x)), rhs)
        rows.append(w)
    return np.stack(rows)


def learn(obs, train, reference):
    labels = obs["labels"][1].astype(float) * 2 - 1
    y = train["b17"]
    late = y + linear.shift(train["b16"], reference)
    heads = reference.copy()
    for name, minus in (("internal", train["bminus"]), ("bypass", late)):
        key = name + "_w"
        np.testing.assert_allclose(
            weighted(y, minus, labels, 1), reference[key], atol=1e-12, rtol=0
        )
        heads[key] = weighted(y, minus, labels, 4)
    normal.check(obs, train, reference, heads)
    return heads


def report():
    from rtm_repair_memodaypairedloss_first import ROWS as first
    from rtm_repair_memodaypairedloss_second import ROWS as second

    frozen = old.read(9119)
    obs, train = old.read(9117), old.read(9118)
    heads = learn(obs, train, frozen)
    seen = set()
    sources = []
    for tag, n in (
        ("valve", 8894),
        ("thin", 8913),
        ("anchorread", 8927),
        ("newexit", 8948),
        ("pairedhint", 8955),
        ("packed", 9007),
        ("centerbank", 9031),
        ("reroute", 9055),
        ("anchorvote", 9064),
        ("tenantflip", 9075),
        ("gradwrite", 9086),
        ("strengthen", 9097),
        ("reflect", 9119),
    ):
        mod = importlib.import_module("rtm_repair_memoday" + tag + "_data")
        for a in mod.read(n).values():
            if a.dtype.kind == "U":
                seen.update(a.flat)
        sources.append(PINS[n])
    rows = first + second
    bank = build(rows, seen)
    bank["reports"] = np.array(rows).reshape(64, 8)[np.arange(64)[:, None], 2 + order()]
    return {
        "run": 9144,
        "registration": REG,
        "sources": sources + [PINS[9117], PINS[9118]],
        "seeds": [914401, 914402],
        "penalty": 4,
        "layout": "Letterpress and curling, bilingual policies. Same axes, two signed readers retrained with fourfold midpoint penalty. New 2-hop observations, half-corruption and restoration.",
    }, heads | bank | experience()


if __name__ == "__main__":
    io.save(file(9144, "data"), *report())
