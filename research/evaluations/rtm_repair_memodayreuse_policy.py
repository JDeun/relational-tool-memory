"""R8557. Freeze every observed prediction and detect any incorrect reuse."""

import numpy as np
import rtm_repair_memodayreuse_data as data


def codes(x, shape, limit=8):
    if (
        x.shape != shape
        or x.dtype.kind not in "iu"
        or (x < 0).any()
        or (x >= limit).any()
    ):
        raise ValueError("Invalid shape or discrete output")
    return x


def check(raw, orders, versions):
    grid = codes(raw["grid"], (256, 4, 3, 32))
    pred = codes(raw["pred"], (256, 4, 15))
    off = codes(raw["off"], (256,))
    tables = codes(raw["tables"], (256, 8, 8))
    choices = codes(raw["choices"], (256,), 2)
    np.testing.assert_array_equal(raw["calls"], [10400] * 3)
    np.testing.assert_array_equal(raw["sizes"][:, 1], 1)
    np.testing.assert_array_equal(raw["sizes"][:, 3], 64)
    np.testing.assert_array_equal(
        grid[:, 1], versions[:, :, choices].transpose(2, 0, 1)
    )
    np.testing.assert_array_equal(
        grid[:, 3], tables[:, versions[:, :, 0], versions[:, :, 1]]
    )
    sample = np.take_along_axis(grid, orders[:, None, None, :], axis=-1).reshape(
        256, 4, 15
    )
    corrected = (grid[:, :, 0] != grid[:, :, 2]).sum(axis=(0, 2))
    changed = (grid[:, :, 0] != grid[:, :, 1]).sum(axis=(0, 2))
    mm = (grid[:, ::2] != grid[:, 1::2]).sum(axis=(0, 2, 3))
    tm = (pred[:, ::2] != pred[:, 1::2]).sum(axis=(0, 2))
    sm = (pred != sample).sum(axis=(0, 2))
    ok = (
        ((mm + tm) == 0)
        & ((sm + corrected).reshape(2, 2).sum(axis=1) == 0)
        & (changed.reshape(2, 2) > 0).all(axis=1)
    )
    return {
        "prediction": np.concatenate(
            (grid[:, :, 0], np.broadcast_to(off[:, None, None], (256, 1, 32))), axis=1
        ),
        "changed": changed,
        "restoreError": corrected,
        "gridMismatch": mm,
        "timedMismatch": tm,
        "sampleMismatch": sm,
        "equivalent": ok,
    }


def stack(results):
    return {k: np.stack([r[k] for r in results]) for k in results[0]}


def report():
    panel = data.read(8553)
    versions = data.read(8554)["versions"]
    out = stack([check(data.read(n), panel["orders"], versions) for n in (8555, 8556)])
    return {
        "run": 8557,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8553, 8554, 8555, 8556)],
        "arms": data.ARMS + ("off",),
        "models": data.MODELS,
        "layout": "Model, prompt in displayed order, arm, order. Changed and restoreError count all clean vs altered and restored rows. Compare two pairs of readers on the full three-version grid, timed requests and their matching grid rows.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8557, "policy"), *report())
