"""Verify the registered writes, controls and frozen-reader audit without scoring labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_live as live
import rtm_carry_online_budget_confirmation_source_covariance_pack as pack

score = pack.score


def verify(path, name):
    meta = score.verify_pair(path)
    if (
        live.LOCK != score.check.sha(pack.DEST.with_suffix(".npz"))
        or pack.REG != live.REG
    ):
        raise ValueError("Changed inputs")
    score.check_live(meta["live"], name)
    index = score.BONES.index(name)
    ref = score.path(5729 + index, "live-" + name)
    score.source.prev.verify(ref, score.TRAINED[index])
    if meta["live"]["revision"] != json.loads(ref.read_text())["live"]["revision"]:
        raise ValueError("Unexpected model revision")
    train, n1, n2 = live.SIZES
    n = n1 + n2
    expected = (live.layer.STEPS * live.layer.BATCH_SIZE + 3 * n) * 3 * 3
    if meta["live"]["hiddenBlockRows"] != 3 * expected:
        raise ValueError("Wrong number of evaluated hidden rows")
    common = {
        "name": name,
        "run": live.RUN[name],
        "parameters": 272,
        "steps": 48,
        "registration": live.REG,
        "inputDigest": live.LOCK,
        "arms": live.ARMS,
        "seeds": live.SEEDS,
        "batchSeeds": live.BATCH,
        "sizes": live.SIZES,
    }
    with np.load(path.with_suffix(".npz")) as f:
        for k, v in common.items():
            np.testing.assert_array_equal(f[k], v)
            np.testing.assert_array_equal(meta[k], v)
        sizes = {
            "encoder": (3, 5, 2, 16, 8),
            "weight": (3, 5, 16),
            "batch": (3, 48, 32),
            "history": (3, 5, 48, 2),
            "writes": (n, 3, 8, 3, 8, 2),
            "features": (n, 3, 8, 3, 16),
            "logits": (n, 3, 8, 3),
        }
        arrays = {k: f[k] for k in sizes}
    for k, x in arrays.items():
        if (
            x.shape != sizes[k]
            or not np.isfinite(x).all()
            or (k != "batch" and x.dtype != np.float64)
        ):
            raise ValueError(f"Invalid run array: {k}")
    np.testing.assert_array_equal(
        arrays["batch"], np.stack([live.batches(j) for j in range(3)])
    )
    with np.load(pack.DEST.with_suffix(".npz")) as f:
        inputs = {k: f[k][train:] for k in live.TENSORS}
    errors = check_arrays(arrays, inputs)
    return meta, errors, arrays["logits"]


def check_arrays(arrays, inputs):
    errors = {"write": 0.0, "logits": 0.0, "direct": 0.0, "restored": 0.0}

    def check(key, x, y, tol):
        value = float(np.abs(x - y).max())
        if not np.isfinite(value) or value > tol:
            raise ArithmeticError(f"{key} mismatch {value}")
        errors[key] = max(value, errors[key])

    for j, arm in enumerate(live.ARMS):
        params = j if j < 5 else 0
        encoder = arrays["encoder"][:, params]
        weight = arrays["weight"][:, params]
        c = inputs[arm if arm in ("rotated", "restored") else "relation"]
        first = np.einsum("ncd,sdk->nsck", 8 * c, encoder[:, 0])
        second = np.einsum("nd,sdk->nsk", 4 * inputs["query"], encoder[:, 1])
        writes = 0.15 * np.tanh(
            np.stack((first, np.broadcast_to(second[:, :, None], first.shape)), axis=-1)
        )
        check("write", writes, arrays["writes"][:, :, j], 1e-12)
        h = arrays["features"][:, :, j]
        a, b = np.moveaxis(writes / 0.1, -1, 0)
        if arm == "product":
            check("direct", h, np.concatenate((a * b, (a * b) ** 2), axis=-1), 1e-12)
        if arm == "mlp":
            check(
                "direct",
                h,
                np.concatenate(
                    (np.tanh(a + b) - np.tanh(b), np.tanh(a - b) + np.tanh(b)), axis=-1
                ),
                1e-12,
            )
        if arm == "off":
            check("direct", h, 0.0, 0.0)
        recomputed = np.log(inputs["base"])[:, None, :] + np.einsum(
            "nsck,sk->nsc", h, weight
        )
        check("logits", recomputed, arrays["logits"][:, :, j], 1e-11)
    for k in ("writes", "features", "logits"):
        check("restored", arrays[k][:, :, 0], arrays[k][:, :, -1], 1e-8)
    return errors


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=live.RUN)
    parser.add_argument("path", type=Path)
    a = parser.parse_args()
    print(verify(a.path, a.name)[1])
