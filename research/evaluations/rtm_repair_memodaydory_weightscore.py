"""Score the training-only screen after publishing all fold margins."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_weight as model


def evaluate(scores, y):
    if (
        scores.shape != (2, 3, 3, 16)
        or scores.dtype != np.float64
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid margin matrix")
    if y.shape != (16,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid binary labels")
    errors = (scores - (4 * y.astype(np.float64) - 2)) ** 2
    hits = ((scores > 0) == y).sum(-1)
    mse = errors.mean(-1)
    by = errors.reshape(2, 3, 3, 4, 4).mean(-1)
    improved = bool(
        (mse[:, 2, 2:] <= 0.95 * mse[:, 2, :2]).all()
        and (hits[:, 2, 2:] >= hits[:, 2, :2]).all()
    )
    beats = bool((mse[:, 2, 2, None, None] < mse[:, :2, :]).all())
    return {
        "hits": hits.tolist(),
        "mse": mse.tolist(),
        "byContext": by.tolist(),
        "improved": improved,
        "beatsDirect": beats,
    }


def report(folder, digest, verify):
    path = folder / "weight.json"
    scores = io.load(path, digest)["scores"]
    meta = json.loads(path.read_text())
    if (
        meta["registration"] != model.REG
        or meta["paths"] != list(model.PATHS)
        or meta["modes"] != list(model.MODES)
        or meta["sources"] != [model.TRAIN, model.source.PINS[9749]]
    ):
        raise ValueError("Wrong screen")
    train, y = model.inputs()
    if verify:
        from rtm_repair_memodaydory_weightcheck import check

        saved = json.loads((folder / "scores.json").read_text())
        if saved["prediction"] != digest:
            raise ValueError("Stale summary")
        diagnostic = json.loads((model.OLD / "diagnostic.json").read_text())
        for i, name in enumerate(model.PATHS):
            for k in range(2):
                old = diagnostic["summary"][name][k]
                np.testing.assert_allclose(
                    scores[k, i, 0],
                    train["base"][k] + np.asarray(old["delta"]),
                    atol=1e-5,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    saved["metrics"]["mse"][k][i][0],
                    old["held_context_mse"],
                    rtol=0,
                    atol=1e-5,
                )
        return {"baselineReproduced": True, **check(train, y, scores, saved["metrics"])}
    return {
        "prediction": digest,
        "paths": model.PATHS,
        "modes": model.MODES,
        "layout": "Training-only held-context screen. Loop, path, transform. byContext adds context, MSE to binary target margins of magnitude two.",
        "metrics": evaluate(scores, y),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["score", "verify"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("digest")
    a = ap.parse_args()
    print(
        json.dumps(
            report(a.folder, a.digest, a.step == "verify"),
            sort_keys=True,
            allow_nan=False,
        )
    )
