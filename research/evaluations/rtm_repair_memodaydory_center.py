"""Screen the pair-common answer state on existing Dory training contexts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_weight as original
from rtm_repair_memodaydory_fit import solve

REG = "de8ea5e2e283cd399a42f2aa146250ba954b10e3"
MODES = ("plain", "shift", "row", "pair")
META = {
    "registration": REG,
    "sources": [original.TRAIN, original.source.PINS[9749]],
    "paths": list(original.PATHS),
    "modes": list(MODES),
    "layout": "Training folds only. Loop, path, mode, held row. RTM is an unclipped first-order estimate. No deployment measurements.",
}


def transform(x, use, mode):
    out = original.transform(x, use, "plain")
    if mode == "plain":
        return out
    if mode not in MODES:
        raise ValueError("Unknown feature transform")
    u = out[:, : out.shape[1] // 2]
    mu = u[use].mean(axis=0)
    if mode == "pair":
        center = original.unit((u[::2] + u[1::2]) / 2 - mu)
        offset = (u[::2] - u[1::2]) / 2
        u[::2] = center + offset
        u[1::2] = center - offset
    elif mode == "row":
        u[:] = original.unit(u - mu)
    else:
        u -= mu
    return out


def predict(train, y):
    if y.shape != (16,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected sixteen binary training labels")
    result = np.full((2, 3, 4, 16), np.nan)
    for k in range(2):
        base = train["base"][k].astype(np.float64)
        jac = train["pre"][k].astype(np.float64)
        for held in range(4):
            use = np.arange(16) // 4 != held
            target = 4 * y[use].astype(np.float64) - 2 - base[use]
            for j, mode in enumerate(MODES):
                x = transform(train["x"][k], use, mode)
                z = transform(train["z"][k], use, mode)
                for i, (features, gradient) in enumerate(
                    ((x, None), (z, None), (x, jac[use]))
                ):
                    weight, basis, _ = solve(features[use], target, gradient)
                    direction = jac[~use] @ basis.T if gradient is not None else 1.0
                    result[k, i, j, ~use] = base[~use] + (
                        (features[~use] @ weight) * direction
                    ).sum(1)
    if not np.isfinite(result).all():
        raise ValueError("Incomplete prediction")
    return result


def freeze(folder):
    scores = predict(*original.inputs())
    io.save(folder / "center.json", META, {"scores": scores})


def evaluate(scores, y):
    if (
        scores.shape != (2, 3, 4, 16)
        or not np.isfinite(scores).all()
        or y.shape != (16,)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid margins or targets")
    err = scores - (4 * y.astype(np.float64) - 2)
    mse = (err**2).mean(-1)
    u, v = err[..., ::2], err[..., 1::2]
    common = (((u + v) / 2) ** 2).mean(-1)
    contrast = (((u - v) / 2) ** 2).mean(-1)
    np.testing.assert_allclose(common + contrast, mse, rtol=1e-12, atol=1e-12)
    right = (scores > 0) == y
    fixed = np.repeat(y[::2] == y[1::2], 2)
    invariant = right[..., fixed].sum(-1)
    conflict = right[..., ~fixed].sum(-1)

    def pair_vs_plain(x, factor):
        return x[:, 2, 3] <= factor * x[:, 2, 0]

    passed = (
        pair_vs_plain(common, 0.95)
        & pair_vs_plain(contrast, 1.05)
        & (mse[:, 2, 3] < mse[:, 2, 0])
        & (invariant[:, 2, 3] >= invariant[:, 2, 0])
        & (conflict[:, 2, 3] >= conflict[:, 2, 0])
    )
    return {
        "mse": mse.tolist(),
        "common": common.tolist(),
        "contrast": contrast.tolist(),
        "hits": right.sum(-1).tolist(),
        "invariant": invariant.tolist(),
        "conflict": conflict.tolist(),
        "perDepth": passed.tolist(),
        "retain": bool(passed.all()),
        "beatsRowMSE": (mse[:, 2, 3] < mse[:, 2, 2]).tolist(),
        "beatsDirectMSE": (mse[:, 2, 3] < mse[:, :2, :].min((1, 2))).tolist(),
    }


def report(folder, digest, verify):
    path = folder / "center.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Unregistered inputs")
    train, y = original.inputs()
    summary = {"seal": digest, **evaluate(raw["scores"], y)}
    if not verify:
        return summary
    from rtm_repair_memodaydory_centeraudit import verify as audit

    saved = json.loads((folder / "scores.json").read_text())
    if saved != summary:
        raise ValueError("Changed scores")
    plain = original.predict(train, y)[:, :, 0]
    np.testing.assert_allclose(raw["scores"][:, :, 0], plain, rtol=1e-5, atol=1e-6)
    return {
        "seal": digest,
        "repeatedBaseline": True,
        **audit(train, y, raw["scores"], saved),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze", "score", "verify"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest", nargs="?")
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.folder)
    else:
        print(
            json.dumps(
                report(a.folder, a.digest, a.command == "verify"),
                sort_keys=True,
                allow_nan=False,
            )
        )
