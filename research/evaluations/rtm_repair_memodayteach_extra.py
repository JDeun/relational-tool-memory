"""R8624. Learn seven targets from previously observed first and second reads."""

import sqlite3

import numpy as np
import rtm_repair_memodayteach_data as data
from rtm_repair_memodaycontext_sql import candidates, generate
from rtm_repair_memodaygain_extra import normalized, unique
from rtm_repair_memodayselect_data import read as first

PENALTIES = (1.0, 0.01, 10.0)


def design(h, f, center):
    a, b = (
        normalized(v.astype(np.float64) - mu)
        for v, mu in zip((h, f), center, strict=True)
    )
    return (np.column_stack([a, b]) / np.sqrt(2), a, b)


def fit(x, targets):
    if (
        len(x) != len(targets)
        or not np.isfinite(x).all()
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Expected aligned finite feature and target rows")
    xm, ym = x.mean(0), targets.mean(0)
    a = x - xm
    gram = a @ a.T
    weights = np.stack(
        [
            a.T @ np.linalg.solve(gram + p * np.eye(len(x)), targets - ym)
            for p in PENALTIES
        ]
    )
    return weights, ym - xm @ weights


def train(j):
    rows, inputs, labels = [], [], []
    for n, load in zip(
        data.HISTORY,
        (first, data.previous.previous.read, data.previous.read),
        strict=True,
    ):
        marked = load(n)["marked"]
        test = load(n + 1)["test"]
        ids, signs = unique(marked, test, load(n + 5)["target"])
        if len(ids) != 128 or not np.all(np.diff(ids) > 0):
            raise ValueError("Expected 128 distinct first arrivals")
        old = load(n + 2 + j)
        teacher = np.tanh(old["dual"][:, 0][:, ids].T.astype(np.float64) / 2)
        y = signs[ids, None].astype(np.float64)
        rows.append(ids)
        inputs.append(
            np.stack(
                [
                    old["single_" + k][128 + ids].astype(np.float64)
                    for k in ("h", "final")
                ]
            )
        )
        labels.append(np.column_stack(((y + teacher) / 2, y, teacher)))
    h, f = np.concatenate(inputs, axis=1)
    targets = np.vstack(labels)
    mu = np.stack([h.mean(0), f.mean(0)])
    out = {"center": mu, "rows": np.stack(rows)}
    for k, x in enumerate(design(h, f, mu)):
        out["weight" + str(k)], out["bias" + str(k)] = fit(x, targets)
    return out


def report():
    old = data.previous.read(8615)
    out = {}
    for j, name in enumerate(data.MODELS):
        p = name + "_"
        for k, v in train(j).items():
            out[p + k] = v
        for key in ("learned", "orientation", "single_mean_h", "finalMean"):
            out[p + key] = old[p + key]
        for key in ("internal_v", "linearF_v", "single"):
            label = "single_s{}_internal_v" if key == "single" else "s{}_" + key
            out[p + key] = np.stack([old[p + label.format(i)] for i in range(3)])
    ledger = generate(862302, 32)
    out.update({"test_" + k: v for k, v in ledger.items()})
    out["test"] = candidates(ledger, ledger["observed"])
    out["wrong"] = candidates(ledger, ledger["changed"])
    out["restored"] = candidates(ledger, ledger["observed"].copy())
    return {
        "run": 8624,
        "registration": data.REG,
        "sources": [data.PINS[n + k] for n in data.HISTORY for k in (0, 1, 2, 3, 5)]
        + [data.PINS[8623]],
        "seed": 862302,
        "sqlite": sqlite3.sqlite_version,
        "selects": 64,
        "history": data.HISTORY,
        "penalties": PENALTIES,
        "layout": "Columns are mixed targets per seed, hard source, then teacher targets per seed. Historical rows only. Fresh two-query orders with changed and corrected evidence.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8624, "extra"), *report())
