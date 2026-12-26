"""R9202. Train separate midpoint and contrast regressions on prior reports."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaybundle_data as b  # noqa: F401
import rtm_repair_memodaylater_data as d

REG = "5a37592df13b6d9dbf838973647533205a51eb27"
NAMES = ("fit", "policy", "score", "verify")
ARMS = ("pair20", "pair18", "outside", "meanOnly", "old20", "direct17", "direct20")


def file(n, label):
    if n not in range(9202, 9206) or label != NAMES[n - 9202]:
        raise ValueError("Unknown contrast readout stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycontrastread-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9202]), d.PINS[n])


def axes(a, other):
    return (a + other) * 0.5, (a - other) * 0.5


def inputs(raw):
    for depth in (20, 18):
        yield "pair" + str(depth), axes(*raw["h" + str(depth)].astype(float))
    yield (
        "outside",
        (
            raw["z20"].astype(float),
            (raw["a"].astype(float) - raw["b"].astype(float)) * 0.5,
        ),
    )


def solve(x, y):
    x = (
        x.reshape(len(x) // 2, 2, 4, -1)
        .transpose(1, 0, 2, 3)
        .reshape(2, -1, x.shape[-1])
    )
    y = y.reshape(len(y) // 2, 2, 4).transpose(1, 0, 2).reshape(2, -1)
    loc = x.mean(1)
    sd = x.std(1)
    sd[sd < 1e-9] = 1.0
    z = (x - loc[:, None]) / sd[:, None]
    bias = y.mean(1)
    mat = z @ z.swapaxes(1, 2) + np.eye(z.shape[1]) * 0.1 * z.shape[2]
    alpha = np.linalg.solve(mat, (y - bias[:, None])[..., None])
    w = (z.swapaxes(1, 2) @ alpha)[..., 0]
    return {"loc": loc, "sd": sd, "w": w, "bias": bias}


def fit(train, labels):
    target = axes(*(2 * labels.astype(float) - 1).transpose(2, 0, 1))
    heads = {}
    for key, features in inputs(train):
        for suffix, x, y in zip(("Mean", "Diff"), features, target, strict=True):
            heads.update({key + suffix + "_" + k: v for k, v in solve(x, y).items()})
    return heads


def report():
    return {
        "run": 9202,
        "registration": REG,
        "sources": [d.PINS[n] for n in (9192, 9193)],
        "layout": "Ridge trained on the mean and half-difference of signed outcomes. All targets are in {-1,0,1}. Train-only standardization per component and language.",
    }, fit(d.read(9193), d.read(9192)["labels"])


if __name__ == "__main__":
    io.save(file(9202, "fit"), *report())
