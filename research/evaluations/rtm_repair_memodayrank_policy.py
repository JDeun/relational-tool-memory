"""R8574. Freeze the rank-one source decisions before revealing test answers."""

import numpy as np
import rtm_repair_memodayrank_data as data
from rtm_repair_memodaycontext_policy import _days, _signs
from rtm_repair_memodayscope_clock import design
from rtm_repair_memodayscope_policy import decisions as original


def decisions(raw, pairs, signs):
    base, ridge = original(raw, pairs, signs)
    extra = raw["extra"]
    if extra.shape != (3, 4, 256) or not np.isfinite(extra).all():
        raise ValueError("Expected static, equal-size, proxy and reversed scores")
    days = np.where(extra[:, :, :, None] >= 0, pairs[:, 0], pairs[:, 1])
    look = raw["values"][:, 0].argmax(-1)
    for k in (0, 3):
        days[:, k] = np.take_along_axis(look, days[:, k], axis=2)
    return np.concatenate((base, days), axis=1), ridge


def parity(raw, pred):
    for k, v in design().items():
        np.testing.assert_array_equal(raw[k], v)
    mismatches = []
    for b in ("1", "8"):
        ix, order = raw["p" + b], raw["o" + b]
        expected = pred[0, list(data.TIMED)][:, ix, order].transpose(1, 0, 2)
        measured = raw["pred" + b]
        if (
            measured.shape != expected.shape
            or measured.dtype != np.int64
            or (measured < 0).any()
            or (measured > 7).any()
        ):
            raise ValueError("Malformed timed outcomes")
        mismatches.append((expected != measured).sum(axis=(0, 2)))
    return np.stack(mismatches)


def report():
    orders = data.read(8571)
    test = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    predictions, ridges, mismatches = [], [], []
    for n in (8572, 8573):
        raw = data.read(n)
        pred, ridge = decisions(raw, test, signs)
        predictions.append(pred)
        ridges.append(ridge)
        mismatches.append(parity(raw, pred))
    return {
        "run": 8574,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8571, 8572, 8573)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "seeds": data.SEEDS,
        "timed": data.TIMED,
        "layout": "Predictions by model, seed, arm, displayed prompt and order. Nonnegative scores use the personal promise. Removing a chosen source disables the date write. Timing mismatches by model, batch size and timed arm.",
    }, {
        "prediction": np.stack(predictions),
        "ridge": np.stack(ridges),
        "signs": signs,
        "timedMismatch": np.stack(mismatches),
    }


if __name__ == "__main__":
    data.io.save(data.file(8574, "policy"), *report())
