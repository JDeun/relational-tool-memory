"""R6124. Build group-specific relation inputs without current test labels."""

import json

import numpy as np
import rtm_repair_select_data as data

io = data.io
PINS = data.PINS
REG = "f7298b73ca40712de9597b0577657b1dfb1c6ce3"
DEST = data.file(6124, "group-data")
SOURCES = (
    (6079, "data", 6080, ""),
    (6096, "fresh", 6097, "fresh-"),
    (6110, "select", 6111, "select-"),
)


def features(points, episode):
    x = points.astype(np.float64).mean(2)
    if x.shape[1] != 6 or x.shape[-1] % 8:
        raise ValueError("Need two records and four queries with eight groups")
    left, right = x[:, 0, None], x[:, 1, None]
    d = left - right
    raw = 2 * (x[:, 2:] - (left + right) / 2) * d
    power = d * d

    def project(top, bottom):
        return np.divide(
            top, bottom, out=np.zeros_like(top), where=bottom > 1e-12
        ).clip(-1, 1)

    overall = project(raw.sum(-1), power.sum(-1))
    group = project(
        raw.reshape(len(x), 4, -1, 8).sum(-2), power.reshape(len(x), 1, -1, 8).sum(-2)
    )
    return (
        np.concatenate([episode[..., None], overall[..., None], group], -1)
        .reshape(-1, 10)
        .astype(np.float32)
    )


def report():
    records = []
    out = {}
    sources = []
    for i, name in enumerate(data.MODELS):
        paths = []
        signs = []
        for base, tag, start, prefix in SOURCES:
            a = io.load(data.file(base, tag), PINS[base])
            path = data.file(start + i, prefix + name)
            raw = io.load(path, PINS[start + i])
            if json.loads(path.read_text())["source"] != PINS[base]:
                raise ValueError("History mismatch")
            ix = raw["reverse"][:-48].reshape(a["prompts"].shape)
            points = raw["mlpInput"][ix]
            positive = features(points, a["episode"])
            negative = features(points[:, [1, 0, 2, 3, 4, 5]], -a["episode"])
            np.testing.assert_array_equal(positive, -negative)
            signs.append(positive)
            paths.append([path.name, PINS[start + i]])
            if i == 0:
                records.append(a["prompts"][:, 2:].reshape(-1, 2))
                if "train" in a:
                    out["train"] = a["train"]
        sources.append(paths)
        out[name] = np.concatenate(signs)
    out["queries"] = np.concatenate(records)
    return {
        "run": 6124,
        "registration": REG,
        "sources": sources,
        "history": [PINS[n] for n in (6079, 6096, 6110)],
        "layout": "32 training, 16 calibration and 144 test rows. Only training labels included. Lexical difference, full projection, then eight interleaved projections.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
