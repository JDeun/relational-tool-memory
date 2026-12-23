"""R8601. Fit first-view gains on the previous policies, freeze all decision heads."""

import sqlite3

import numpy as np
import rtm_repair_memodaygain_data as data
import rtm_repair_memodayselect_data as previous
from rtm_repair_memodaycontext_policy import _signs
from rtm_repair_memodaycontext_sql import candidates, generate
from rtm_repair_memodaygain_value import fit


def unique(marked, days, target):
    """Use at most one historical label per distinct encoded policy."""
    _, idx, back = np.unique(marked, return_index=True, return_inverse=True)
    keep = (days[:, 0] == target).all(1)
    drop = (days[:, 1] == target).all(1)
    if (
        len(idx) != 128
        or not (keep ^ drop).all()
        or not np.array_equal(keep, keep[idx][back.ravel()])
    ):
        raise ValueError("Historical targets do not define 128 unique policies")
    return np.sort(idx), np.where(keep, 1, -1)


def normalized(x):
    x = x.astype(np.float64)
    length = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(length > 0, length, 1.0)


def direct_fit(h, f, center, y):
    z = np.hstack([normalized(q - center[i]) for i, q in enumerate((h, f))]) / np.sqrt(
        2
    )
    mean = z.mean(axis=0)
    z -= mean
    w = z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)), y - y.mean())
    return w, np.asarray(y.mean() - mean @ w)


def report():
    public = previous.read(8584)
    old = previous.read(8585)
    frozen = previous.read(8588)
    prior = previous.read(8589)
    ids, y = unique(public["marked"], old["test"], prior["target"])
    signs = _signs(old["train"], old["trainY"])
    out = {k: v for k, v in old.items() if k.startswith(("train", "qwen_", "gemma_"))}
    ledger = generate(860002, 32)
    out.update({"test_" + k: v for k, v in ledger.items()})
    out["test"] = candidates(ledger, ledger["observed"])
    out["wrong"] = candidates(ledger, ledger["changed"])
    out["restored"] = candidates(ledger, ledger["observed"].copy())
    out["calibrationRows"] = ids
    for j, name in enumerate(data.MODELS):
        raw = previous.read(8586 + j)
        p = name + "_"
        h, f = [
            raw["single_" + k][128 + ids].astype(np.float64) for k in ("h", "final")
        ]
        model = fit(
            h, f, frozen["single"][j][:, :, ids], frozen["dual"][j][:, :, ids], y[ids]
        )
        model["direct"], model["intercept"] = direct_fit(h, f, model["center"], y[ids])
        # Linearize the original two-view H ridge for the timed implementation.
        x = raw["h"][:128].astype(np.float64)
        model["ridgeMean"] = x.mean(0)
        x = normalized(x - model["ridgeMean"])
        model["ridge"] = x.T @ np.linalg.solve(x @ x.T + 0.01 * np.eye(len(x)), signs)
        out.update({p + "gain_" + k: v for k, v in model.items() if k != "target"})
        out.update(
            {
                p + "single_" + k: v
                for k, v in raw.items()
                if k.startswith(("s0_", "s1_", "s2_", "mean_"))
                or k in ("orientation", "params")
            }
        )
    return {
        "run": 8601,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8584, 8585, 8586, 8587, 8588, 8589, 8600)],
        "seed": 860002,
        "sqlite": sqlite3.sqlite_version,
        "selects": 64,
        "layout": "Fit on 128 unique historical first activations. Retain previous single and dual readers. Do not export calibration outcomes or test source labels. Qwen and Gemma have different gain predictors.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8601, "extra"), *report())
