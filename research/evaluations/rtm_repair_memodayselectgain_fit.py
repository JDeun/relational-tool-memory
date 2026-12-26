"""R9590. Freeze two equally trained relevance heads before any new model inputs."""

import numpy as np
import rtm_repair_memodayselectgain_data as m
from rtm_repair_memodayreflect_linear import fit, predict
from rtm_repair_memodayselectgain_certificate import check

KEYS = ("contrast", "plain")


def features(x, control):
    if (
        x.shape != control.shape
        or x.shape[0] != 2
        or not all(np.isfinite(v).all() for v in (x, control))
    ):
        raise ValueError("Expected two finite paired reports and their controls")
    a, b = x.astype(float)
    c, d = control.astype(float)
    return np.abs((a - b) - (c - d)), np.abs(a - b)


def train(actual, neutral, labels):
    if actual.shape[:4] != (5, 2, 64, 4) or labels.shape != (5, 64, 4):
        raise ValueError("Expected five training panels")
    values = features(actual.swapaxes(0, 1), neutral.swapaxes(0, 1))
    params = {}
    oof = np.empty((2, 5, 64, 4))
    for i, key in enumerate(KEYS):

        def subset(k, field=key, table=values[i]):
            return fit(
                table[k].reshape(-1, 4, actual.shape[-1]),
                labels[k].reshape(-1, 4),
                field,
            )

        params.update(subset(slice(None)))
        for j in range(5):
            oof[i, j] = predict(values[i][j], subset(np.arange(5) != j), key)
    return params, oof


def report():
    y = []
    sources = [9588, 9589]
    for module, data, raw in m.TRAIN:
        labels = m.focus.labels(module.read(data)["index"])
        y.append(np.where(labels[..., 0] != labels[..., 1], 1.0, -1.0))
        sources.extend((data, raw, raw + 1))
    labels = np.stack(y)
    rows, errors = [], []
    out = {}
    for i, k in enumerate("qg"):
        actual = np.stack([source.read(n + i)["x"] for source, _, n in m.TRAIN])
        base = m.read(9588 + i)
        if (
            base["neutral"].shape != actual.shape
            or base["ns"].min() <= 0
            or base["lengths"].min() <= 0
        ):
            raise ValueError("Invalid control observations")
        params, oof = train(actual, base["neutral"], labels)
        errors.append(check(i, actual, base["neutral"], labels, params, oof))
        out.update({k + "_" + name: a for name, a in params.items()})
        rows.append(oof)
    out["oof"] = np.stack(rows)
    out["error"] = np.stack(errors)
    out["accuracy"] = ((out["oof"] > 0) == (labels > 0)).mean((-1, -2))
    return {
        "run": 9590,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in sources],
        "layout": "Per model and language on five prior panels. Contrast and plain ridge coefficients. Held-out-panel margins and accuracy by model, method, panel. Independent primal verification. No R9586 or R9587 inputs.",
    }, out


if __name__ == "__main__":
    m.io.save(m.file(9590, "fit"), *report())
