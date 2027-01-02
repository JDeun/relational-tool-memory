"""Fit coefficients after sealing the training features, before the physical test."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_margincheck import check
from rtm_repair_memodaydory_marginfit import LOSSES, PATHS, fit
from rtm_repair_memodaydory_marginscreen import FOCUS, FOCUS_HASH
from rtm_repair_memodaydory_mistake_prepare import TRAIN, targets
from rtm_repair_memodaydory_mistake_run import QUESTIONS, REG
from rtm_repair_memodaydory_mistake_run import TRAIN as INPUT
from rtm_repair_memodaydory_mistake_trainrun import expected


def validate(raw):
    for k, d in (
        ("x", 6145),
        ("z", 6145),
        ("base", 0),
        ("pre", 3072),
        ("late", 3072),
        ("norm", 0),
    ):
        a = raw[k]
        if (
            a.dtype != np.float32
            or not np.isfinite(a).all()
            or a.shape != ((64, d) if d else (64,))
        ):
            raise ValueError("Bad training field " + k)
    for k in ("x", "z"):
        f = raw[k]
        np.testing.assert_array_equal(f[:, -1], 1)
        for part in (f[:, :3072], f[:, 3072:-1]):
            np.testing.assert_allclose(
                np.linalg.norm(part, axis=1), 1, atol=1e-5, rtol=0
            )
    for k in ("ns", "peak", "baseline", "lengths"):
        a = raw[k]
        if (
            a.shape != ((64,) if k == "lengths" else (16,))
            or a.dtype != np.int64
            or (a <= 0).any()
        ):
            raise ValueError("Invalid training timing, memory or length")
    if (raw["peak"] < raw["baseline"]).any() or (raw["norm"] <= 0).any():
        raise ValueError("Invalid training peak or state norm")


def inputs(folder, digest):
    path = folder / "train.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if (
        any(info.get(k) != v for k, v in expected(INPUT).items())
        or io.sha(folder / "training-text.npz") != INPUT
        or io.sha(folder / "questions.npz") != QUESTIONS
        or io.sha(FOCUS) != FOCUS_HASH
    ):
        raise ValueError("Mismatched training provenance")
    validate(raw)
    y = targets(TRAIN)[0].astype(np.float64).ravel()
    with np.load(FOCUS) as f:
        prior = {"prior_" + k + s: f[k + s][0] for k in PATHS for s in ("W", "V")}
    return raw, y, prior


def solutions(raw, y):
    for loss in LOSSES:
        for name in PATHS:
            x = raw["z" if name == "directZ" else "x"]
            gradient = raw["pre"] if name == "rtm" else None
            yield loss + "_" + name, (x, raw["base"], y, gradient), loss


def produce(raw, y, prior):
    arrays = dict(prior)
    for key, args, loss in solutions(raw, y):
        arrays[key + "W"], arrays[key + "V"] = fit(*args, loss)
    return arrays


def audit(raw, y, prior, values):
    if len(values) != 18:
        raise ValueError("Incomplete fitted maps")
    for key, v in prior.items():
        np.testing.assert_array_equal(v, values[key], strict=True)
    results = {}
    for key, args, loss in solutions(raw, y):
        w, v = values[key + "W"], values[key + "V"]
        fields = check(*args, w, v, loss)
        x, b, _, g = args
        move = x.astype(float) @ w @ v
        if g is not None:
            norm = np.linalg.norm(move, axis=1)
            ratio = 0.05 * raw["norm"] / np.maximum(norm, 1e-12)
            step = (move * g).sum(1)
            fields["clipped"] = int((ratio < 1).sum())
            fields["meanUnclippedL2"] = float(norm.mean())
            step *= np.minimum(1, ratio)
        else:
            step = move[:, 0]
        fields["trainingHits"] = int(((b + step > 0) == y).sum())
        results[key] = fields
    return {
        "trainingOnly": "Internal hits use capped first-order estimates; directly corrected scores use the captured raw features.",
        "baseHits": int(((raw["base"] > 0) == y).sum()),
        "baseAdequate": int((((2 * y - 1) * raw["base"]) >= 2).sum()),
        "gradientSeconds": float(raw["ns"].sum() / 1e9),
        "gradientPeakMiB": float(raw["peak"].max() / 2**20),
        "gradientExtraMiB": float((raw["peak"] - raw["baseline"]).max() / 2**20),
        "maps": results,
    }


def prepare(folder, digest, verify):
    raw, y, prior = inputs(folder, digest)
    info = {
        "registration": REG,
        "training": digest,
        "prior": FOCUS_HASH,
        "questions": QUESTIONS,
    }
    path = folder / "weights.json"
    if verify:
        meta = json.loads(path.read_text())
        if any(meta.get(k) != v for k, v in info.items()):
            raise ValueError("Different training or test inputs")
        values = io.load(path, io.sha(path))
    else:
        values = produce(raw, y, prior)
        audit(raw, y, prior, values)
        with redirect_stdout(sys.stderr):
            io.save(path, info, values)
    return {
        "training": digest,
        "coefficients": io.sha(path.with_suffix(".npz")),
        **audit(raw, y, prior, values),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fit", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    a = parser.parse_args()
    print(
        json.dumps(
            prepare(a.folder, a.digest, a.command == "verify"),
            allow_nan=False,
            sort_keys=True,
        )
    )
