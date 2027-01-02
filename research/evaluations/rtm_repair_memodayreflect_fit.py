"""R9119. Freeze all six projections and a distinct bilingual evaluation bank."""

import importlib

import numpy as np
import rtm_repair_memodayreflect_data as data
import rtm_repair_memodayreflect_linear as linear
import rtm_repair_memodayreflect_normal as normal
from rtm_repair_memodayreroute_data import build


def heads(obs, train):
    ya, yb = 2 * obs["labels"].astype(float) - 1
    out = linear.fit(train["a16"], ya, "axis")
    b17 = train["b17"]
    bypass = b17 + linear.shift(train["b16"], out)
    for key, negative in (("internal", train["bminus"]), ("bypass", bypass)):
        out.update(
            linear.fit(
                np.concatenate([b17, negative]),
                np.concatenate([yb, -yb]),
                key,
                copies=2,
            )
        )
    x = np.concatenate([train["a16"], train["b16"]])
    y = np.concatenate([train["a17"], b17])
    truth = np.concatenate([ya, yb])
    for key, values in (
        ("f16", x),
        ("f17", y),
        ("joint", np.concatenate([x, y], axis=-1)),
    ):
        out.update(linear.fit(values, truth, key))
    return out


def order():
    return np.random.default_rng(911701).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(np.int64)


def experience():
    rng = np.random.default_rng(911702)
    codes = rng.choice(10**6, size=(32, 2), replace=False)
    rule = rng.integers(2, size=32)
    row = rng.integers(2, size=(2, 32))
    left = np.stack([codes, codes]).repeat(2, axis=1)
    right = np.empty((2, 32, 2, 2), int)
    for t, i in np.ndindex(2, 32):
        slot = np.arange(2) ^ row[t, i]
        right[t, i, :, 0] = codes[i, slot]
        right[t, i, :, 1] = slot ^ rule[i] ^ t
    bad = np.zeros(32, bool)
    for j in (0, 16):
        bad[j + rng.choice(16, size=8, replace=False)] = True
    right = right.repeat(2, axis=1)
    damaged = right.copy()
    damaged[:, bad.repeat(2), :, 1] ^= 1
    return {"left": left, "right": np.stack([right, damaged, right])}


def report():
    from rtm_repair_memodayreflect_first import ROWS as first
    from rtm_repair_memodayreflect_second import ROWS as second

    obs, train = data.read(9117), data.read(9118)
    params = heads(obs, train)
    normal.check(obs, train, params)
    for k in ("axis_loc", "axis_sd", "axis_w", "axis_bias"):
        np.testing.assert_array_equal(train[k], params[k])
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
    ):
        mod = importlib.import_module("rtm_repair_memoday" + tag + "_data")
        for a in mod.read(n).values():
            if a.dtype.kind == "U":
                seen.update(a.flat)
        sources.append(data.PINS[n])
    rows = first + second
    bank = build(rows, seen)
    bank["reports"] = np.array(rows).reshape(64, 8)[np.arange(64)[:, None], 2 + order()]
    return {
        "run": 9119,
        "registration": data.REG,
        "sources": sources + [data.PINS[9117], data.PINS[9118]],
        "seeds": [911701, 911702],
        "layout": "English then Korean per policy, four permuted held-out reports. Two-hop historical rows as in R9098. Signed readers trained on B and direct readers on both A and B. No held-out report contributes a feature or response to training.",
    }, params | bank | experience()


if __name__ == "__main__":
    data.io.save(data.file(9119, "fit"), *report())
