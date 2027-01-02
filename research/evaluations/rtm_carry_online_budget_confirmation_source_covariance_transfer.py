"""R5763/64. Apply sealed covariance adapters to two unlabeled CI flows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_live as live
import torch

RUN = {"qwen": 5763, "gemma": 5764}
OUTPUTS = {"logits": (), "writes": (8, 2), "features": (16,)}


def _tensor(f, key, shape):
    a = f[key]
    if a.dtype != np.float64 or a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key} tensor")
    return torch.from_numpy(a)


def inputs(path, lock):
    """Accept only the five feature tensors, two lengths, run and registration."""
    if live.sha(path) != lock:
        raise ValueError("Holdout input digest mismatch")
    with np.load(path, allow_pickle=False) as f:
        keys = (*live.TENSORS, "sizes", "run", "registration")
        if sorted(f.files) != sorted(keys):
            raise ValueError("Unexpected holdout fields")
        sizes, run, registration = f["sizes"], f["run"], f["registration"]
        if (
            sizes.dtype.kind not in "iu"
            or sizes.shape != (2,)
            or (sizes <= 0).any()
            or run.shape != ()
            or run.dtype.kind not in "iu"
            or run.item() != 5762
            or registration.shape != ()
            or registration.dtype != np.dtype("U40")
            or len(registration.item()) != 40
        ):
            raise ValueError("Invalid holdout metadata")
        sizes = tuple(map(int, sizes))
        parts = [
            _tensor(f, key, (sum(sizes), *suffix))
            for key, suffix in zip(
                live.TENSORS, ((3, 16), (16,), (3,), (3, 16), (3, 16)), strict=True
            )
        ]
    live.layer._inputs(*parts[:3])
    torch.testing.assert_close(parts[0], parts[-1], rtol=0, atol=1e-14)
    return parts, sizes, registration.item()


def parameters(name, path, lock):
    """Load the two shared parameter tensors. Training traces are never inputs."""
    if live.sha(path) != lock:
        raise ValueError("Frozen weight digest mismatch")
    expected = {
        "run": live.RUN[name],
        "name": name,
        "seeds": live.SEEDS,
        "arms": live.ARMS,
        "steps": live.layer.STEPS,
        "registration": live.REG,
    }
    with np.load(path, allow_pickle=False) as f:
        for k, value in expected.items():
            if k not in f or not np.array_equal(f[k], value):
                raise ValueError(f"Wrong training metadata for {k}")
        shape = (len(live.SEEDS), len(live.layer.METHODS))
        writer = _tensor(f, "encoder", (*shape, 2, 16, 8))
        head = _tensor(f, "weight", (*shape, 16))
    return [
        [[writer[i, j], head[i, j]] for j in range(shape[1])] for i in range(shape[0])
    ]


def run(name, model, weights, data, out, *, inputs_lock, weights_lock):
    parts, sizes, registration = inputs(data, inputs_lock)
    params = parameters(name, weights, weights_lock)
    out.mkdir(parents=True, exist_ok=True)
    dest = (
        out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-ci_holdout-{name}.json"
    )
    raw = dest.with_suffix(".npz")
    if dest.exists() or raw.exists():
        raise FileExistsError("Use a fresh output directory")
    reader = live.Live(name, model, out)
    rows, seconds = [], []
    for seed, p in zip(live.SEEDS, params, strict=True):
        start = perf_counter()
        rows.append(live.predict(reader, parts, p))
        seconds.append(perf_counter() - start)
        print(name, seed, "forecast", round(seconds[-1], 2), flush=True)
    arrays = {}
    for key, suffix in OUTPUTS.items():
        values = np.stack([r[key] for r in rows], axis=1)
        if (
            values.shape != (sum(sizes), len(live.SEEDS), len(live.ARMS), 3, *suffix)
            or values.dtype != np.float64
            or not np.isfinite(values).all()
        ):
            raise ArithmeticError(f"Invalid holdout {key}")
        np.testing.assert_allclose(values[:, :, 0], values[:, :, -1], rtol=0, atol=1e-8)
        arrays[key] = values
    # Audit writes from both flows even if the two lengths are very different.
    sample_rows = np.concatenate(
        [
            np.linspace(0, sizes[0] - 1, 4, dtype=int),
            np.linspace(sizes[0], sum(sizes) - 1, 4, dtype=int),
        ]
    )
    sample = arrays["writes"][sample_rows, np.arange(8) % 3, 0, np.arange(8) % 3]
    audit = reader.finish(torch.from_numpy(sample))
    common = {
        "run": RUN[name],
        "registration": registration,
        "name": name,
        "inputDigest": inputs_lock,
        "weightsDigest": weights_lock,
        "trainedRun": live.RUN[name],
        "trainingRegistration": live.REG,
        "seeds": live.SEEDS,
        "batchSeeds": live.BATCH,
        "arms": live.ARMS,
        "sizes": sizes,
        "parameters": 272,
        "steps": live.layer.STEPS,
    }
    if live.sha(data) != inputs_lock or live.sha(weights) != weights_lock:
        raise ValueError("Locked files changed during prediction")
    with raw.open("xb") as f:
        np.savez_compressed(f, **common, **arrays)
    with np.load(raw, allow_pickle=False) as f:
        for key, value in {**common, **arrays}.items():
            np.testing.assert_array_equal(f[key], value)
    doc = {
        **common,
        "live": audit,
        "seconds": seconds,
        "raw": live.sha(raw),
        "axes": {
            "logits/writes/features": "holdout row, seed, arm, class, then vector axes",
            "seconds": "seed, all eight arms including controls",
        },
    }
    with dest.open("x") as f:
        f.write(
            json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n"
        )
    print(live.sha(dest), flush=True)


def main(argv=None):
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "weights", "data", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--inputs-lock", required=True)
    parser.add_argument("--weights-lock", required=True)
    run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
