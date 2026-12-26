"""Local text and training weights only. The worker never needs a test key."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_weight as source
from rtm_repair_memodaydory_fit import solve


def design():
    rng = np.random.default_rng(976601)
    return rng.permutation(8), rng.permutation(32).reshape(8, 4)


def build(rows):
    if rows.shape != (8, 2, 6) or rows.dtype.kind != "U":
        raise ValueError("Expected eight bilingual situations")
    codes, layout = design()
    items = []
    for i in layout.ravel():
        j, question, language = i // 4, i // 2 % 2, i % 2
        row = rows[j, language]
        code = int(codes[j])
        pivot = code >> 2
        pair = []
        for side in (0, 1):
            bits = [(code >> 1) & 1] * 2
            bits[pivot] = int(side == (code & 1))
            pair.append(row[2 + 2 * (1 - bits[0]) + 1 - bits[1]])
        if pair[0] == pair[1] or row[0] == row[1]:
            raise ValueError("Expected distinct reports and questions")
        items.append([row[question], *pair])
    return np.asarray(items)


def fitted(train, y, old):
    if y.shape != (16,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected balanced pilot training rows")
    out = {}
    residual = (4 * y - 2) - train["base"][0]
    for path, tag, key in (
        ("directX", "X", "x"),
        ("directZ", "Z", "z"),
        ("rtm", "RTM", "x"),
    ):
        x = train[key][0].astype(np.float64)
        d = x.shape[1] // 2
        u = x[:, :d]
        mu = u.mean(0)
        offset = (u[::2] - u[1::2]) / 2
        center = source.unit((u[::2] + u[1::2]) / 2 - mu)
        paired = np.stack((center + offset, center - offset), 1).reshape(16, d)
        out[path + "W"] = old[path + "W"][0]
        out[path + "V"] = old[path + "V"][0]
        out[path + "Mu"] = mu.astype(np.float32)
        for prefix, answer in (("row", source.unit(u - mu)), ("pair", paired)):
            feat = np.column_stack((answer, x[:, d:]))
            g = train["pre"][0] if path == "rtm" else None
            w, v, _ = solve(feat, residual, g)
            out[prefix + tag + "W"] = w
            out[prefix + tag + "V"] = v
            out[prefix + tag + "Mu"] = mu.astype(np.float32)
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in out.values()):
        raise ValueError("Expected finite FP32 parameters")
    return out


def prepare(folder):
    from rtm_repair_memodaydory_twostate_data import ROWS

    train, y = source.inputs()
    with np.load(source.OLD / "fit.npz") as old:
        params = fitted(train, y, old)
    text = build(np.asarray(ROWS))
    for name, fields in (("questions", {"text": text}), ("weights", params)):
        path = folder / (name + ".npz")
        with path.open("xb") as f:
            np.savez(f, **fields)
        print(name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
