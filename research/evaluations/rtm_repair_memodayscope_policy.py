"""R8567. Freeze decisions at each of 18 source and date readout combinations."""

import numpy as np
import rtm_repair_memodayscope_data as data
from rtm_repair_memodaycontext_policy import _days, _ridge, _signs
from rtm_repair_memodayscope_clock import design


def decisions(raw, pairs, signs):
    # Only training evidence labels enter the ridge fits.
    ridge = np.concatenate([_ridge(raw[k], signs) for k in ("h", "final")])
    score = raw["scores"]
    days = raw["values"]
    off = raw["off"]
    if (
        score.shape != (3, 5, 256)
        or days.shape != (3, 3, 256, 8, 8)
        or off.shape != (2, 256, 8)
        or not all(np.isfinite(x).all() for x in (score, days, off))
    ):
        raise ValueError("Expected three fitted sources with full day readouts")
    lookup = days.argmax(-1)

    def choose(x):
        return np.where(x[..., None] >= 0, pairs[:, 0], pairs[:, 1])

    def write(selected, path=0):
        return np.take_along_axis(lookup[:, path], selected, axis=2)

    steer, zero, linear_h, mlp, linear_f = (choose(x) for x in score.transpose(1, 0, 2))
    main = write(steer)
    disabled = np.broadcast_to(off[0].argmax(-1)[None, :, None], main.shape)
    personal = score[:, 0, :, None] >= 0
    flip = write(np.where(personal, pairs[:, 1], pairs[:, 0]))
    kernel = np.broadcast_to(choose(ridge), (3, 4, 256, 32))
    cols = (
        main,
        write(zero),
        write(mlp),
        linear_h,
        mlp,
        *kernel.transpose(1, 0, 2, 3),
        zero,
        linear_f,
        disabled,
        np.where(personal, disabled, main),
        np.where(personal, main, disabled),
        steer,
        write(steer, 1),
        write(steer, 2),
        flip,
    )
    pred = np.stack(cols, axis=1)
    if pred.shape != (3, 18, 256, 32):
        raise AssertionError("Unexpected arm order")
    return pred, ridge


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
    orders = data.read(8564)
    test = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    predictions, ridges, mismatches = [], [], []
    for n in (8565, 8566):
        raw = data.read(n)
        pred, ridge = decisions(raw, test, signs)
        predictions.append(pred)
        ridges.append(ridge)
        mismatches.append(parity(raw, pred))
    return {
        "run": 8567,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8564, 8565, 8566)],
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
    data.io.save(data.file(8567, "policy"), *report())
