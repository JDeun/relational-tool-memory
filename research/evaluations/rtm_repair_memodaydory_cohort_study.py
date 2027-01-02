"""Two seals: newly observed states, then held-cohort predictions and weights."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_cohort_collect import LAYERS, QUESTIONS, REG, expected
from rtm_repair_memodaydory_cohort_fit import fold
from rtm_repair_memodaydory_cohort_screen import PLANS, screen
from rtm_repair_memodaydory_mistake_prepare import design, targets
from rtm_repair_memodaydory_null_audit import row_order

SEEDS = (980001, 980101, 980301)


def reorder(raw, width=3072):
    specs = {
        "lengths": (np.int64, (3, 8, 8)),
        "briefLengths": (np.int64, (3, 8, 8)),
        "states": (np.float32, (3, 8, len(LAYERS), 8, width)),
        "margin": (np.float32, (3, 8, 8)),
    }
    if set(raw) != set(specs) or any(
        raw[k].dtype != t or raw[k].shape != shape or not np.isfinite(raw[k]).all()
        for k, (t, shape) in specs.items()
    ):
        raise ValueError("Wrong endpoint archive")
    if (raw["briefLengths"] <= 0).any() or (
        raw["briefLengths"] >= raw["lengths"]
    ).any():
        raise ValueError("Bad isolation lengths")
    histories, labels, bases, layouts = [], [], [], []
    for i, seed in enumerate(SEEDS):
        layout = design(seed)[1]
        p = row_order(layout)
        if not np.array_equal(p.reshape(32, 2)[layout].ravel(), np.arange(64)):
            raise ArithmeticError("Invalid panel order")
        y = targets(seed)[0].ravel()[p]
        same = y[:, ::2] == y[:, 1::2]
        if (
            y.sum() != 32
            or same.sum() != 16
            or y[:, ::2][same].sum() != 8
            or y[:, ::2][~same].sum() != 8
        ):
            raise ValueError("Unexpected distribution in archived training panel")
        histories.append(
            np.stack(
                [
                    raw["states"][i, :, a].reshape(64, width)[p]
                    for a in range(len(LAYERS))
                ]
            )
        )
        labels.append(y)
        bases.append(raw["margin"][i].ravel()[p] > 0)
        layouts.append(layout)
    return np.stack(histories), np.stack(labels), np.stack(bases), layouts


def forecast(h, labels):
    out = {}
    for i in range(3):
        for j, layer in enumerate(LAYERS):
            scores = fold(h[:, j], labels, i)
            for k, v in scores.items():
                out[f"c{i}_l{layer}_{k}"] = v
    return out


def load(folder, seal):
    p = folder / "cohort.json"
    raw = io.load(p, seal)
    manifest = json.loads(p.read_text())
    if not manifest.pop("torch") or manifest != {
        **expected(),
        "raw": io.sha(p.with_suffix(".npz")),
    }:
        raise ValueError("Unexpected physical settings")
    return raw, reorder(raw)


def meta(seal):
    return {
        "registration": REG,
        "cohort": seal,
        "seeds": list(SEEDS),
        "trainingOnly": True,
        "heldOut": list(QUESTIONS),
        "layers": list(LAYERS),
    }


def train(folder, seal):
    _, (h, labels, _, _) = load(folder, seal)
    data = forecast(h, labels)
    io.save(folder / "predictions.json", meta(seal), data)


def report(predictions, labels, bases, layouts):
    results = {}
    for i, name in enumerate(QUESTIONS):
        scores = {}
        for j in LAYERS:
            prefix = f"c{i}_l{j}_"
            scores[j] = {
                k.removeprefix(prefix): v
                for k, v in predictions.items()
                if k.startswith(prefix) and not k.startswith(prefix + "weight_")
            }
        results[name] = screen(scores, bases[i], labels[i], layouts[i])
    passed = [
        j
        for _, j, _ in PLANS
        if all(r["plans"][j]["passesBound"] for r in results.values())
    ]
    return {
        "cohorts": results,
        "passingBounds": passed,
        "anyVacuous": any(
            p["vacuous"] for r in results.values() for p in r["plans"].values()
        ),
    }


def audit(folder, seal, forecast_seal):
    raw, (h, labels, bases, layouts) = load(folder, seal)
    p = folder / "predictions.json"
    predicted = io.load(p, forecast_seal)
    if json.loads(p.read_text()) != {
        **meta(seal),
        "raw": io.sha(p.with_suffix(".npz")),
    }:
        raise ValueError("Wrong experiment")
    fresh = forecast(h, labels)
    if set(predicted) != set(fresh) or any(
        v.shape != predicted[k].shape
        or v.dtype != predicted[k].dtype
        or v.tobytes() != predicted[k].tobytes()
        for k, v in fresh.items()
    ):
        raise ArithmeticError("Prediction or weights changed")
    totals = raw["briefLengths"].sum(axis=(1, 2))
    padded = 8 * raw["briefLengths"].max(axis=2).sum(axis=1)
    return {
        **meta(seal),
        "predictions": forecast_seal,
        "tokens": totals.tolist(),
        "padded": padded.tolist(),
        "exactReproduction": True,
        "swapsChecked": True,
        **report(predicted, labels, bases, layouts),
    }


if __name__ == "__main__":
    mode, folder, *keys = sys.argv[1:]
    if mode == "train":
        train(Path(folder), *keys)
    elif mode == "score":
        print(json.dumps(audit(Path(folder), *keys), sort_keys=True, allow_nan=False))
    else:
        raise ValueError("Unknown mode")
