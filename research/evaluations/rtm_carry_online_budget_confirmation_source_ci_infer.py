"""R5731/32/35. Replay frozen CI readers using only the supplied feature matrix."""

import argparse
import json
import resource
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_live as live
import torch

RUNS = (5731, 5732, 5735)
_OUTPUT = (("logits", (3,), 1e-8), ("writes", (8, 2), 0), ("features", (16,), 1e-7))


def _parameters(name, path):
    expected = {
        "run": live.RUN[name],
        "name": name,
        "registration": live.REG,
        "source": live.LOCK,
        "steps": live.STEPS,
        "seeds": live.SEEDS,
        "batchSeeds": live.BATCH_SEEDS,
        "methods": live.METHODS,
        "arms": live.ARMS,
    }
    shape = (len(live.SEEDS), len(live.METHODS))
    with np.load(path, allow_pickle=False) as data:
        for key, value in expected.items():
            if key not in data or not np.array_equal(data[key], value):
                raise ValueError(f"Unexpected CI training field {key}")
        tensors = []
        for field, tail in (
            ("encoder", (2, 9, 8)),
            ("weight", (32, 3)),
            ("bias", (3,)),
        ):
            value = data[field]
            if (
                value.shape != (*shape, *tail)
                or value.dtype != np.float64
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid trained CI parameter {field}")
            tensors.append(torch.from_numpy(value))
    return [
        [[t[i, j] for t in tensors] for j in range(shape[1])] for i in range(shape[0])
    ]


def _inputs(path):
    with path.open("rb") as source:
        x = np.load(source, allow_pickle=False)
        if isinstance(x, np.lib.npyio.NpzFile):
            x.close()
            raise TypeError("Expected a single NPY matrix")
        if (
            source.read(1)
            or x.dtype != np.float64
            or x.ndim != 3
            or not len(x)
            or x.shape[1:] != (2, 8)
            or not np.isfinite(x).all()
            or (np.abs(x) > 1).any()
        ):
            raise ValueError("Expected only a finite FP64 CI feature matrix in [-1,1]")
    return torch.from_numpy(x)


@torch.no_grad()
def _infer(reader, x, params):
    size = (len(x), len(live.SEEDS), len(live.ARMS))
    arrays = {key: np.empty((*size, *tail)) for key, tail, _ in _OUTPUT}
    seconds = []
    for i, seed_params in enumerate(params):
        start = perf_counter()
        for offset in range(0, len(x), 32):
            batch = x[offset : offset + 32]
            scores = live.predict(reader, batch, seed_params)
            for (key, tail, _), values in zip(_OUTPUT, scores, strict=True):
                if (
                    values.shape != (len(live.ARMS), len(batch), *tail)
                    or values.dtype != torch.float64
                ):
                    raise ValueError(f"Unexpected output shape or dtype for {key}")
                arrays[key][offset : offset + len(batch), i] = values.transpose(
                    0, 1
                ).numpy()
        seconds.append(perf_counter() - start)
    for key, _, tolerance in _OUTPUT:
        values = arrays[key]
        if not np.isfinite(values).all():
            raise ArithmeticError(f"Nonfinite {key}")
        np.testing.assert_allclose(
            values[:, :, -1], values[:, :, 0], rtol=0, atol=tolerance
        )
    # Same 3/3/2 split of the first eight hidden writes as during training.
    rows = np.arange(min(8, len(x)))
    probe = torch.from_numpy(arrays["writes"][rows, rows // 3, 0])
    audit = reader.finish(probe)
    return arrays, seconds, audit


def run(name, model, weights, inputs, out, run):
    """Write once, or verify a completed pair and return its original JSON hash."""
    if name not in live.RUN or run not in RUNS:
        raise ValueError("Unexpected inference backbone or run")
    model, weights, inputs, out = map(Path, (model, weights, inputs, out))
    stem = out / f"rtm-autoresearch-{run}-confirmation-source-ci_infer-{name}.json"
    raw = stem.with_suffix(".npz")
    if stem.exists() != raw.exists():
        raise ValueError("Incomplete CI inference archive")
    common = {
        "run": run,
        "name": name,
        "weights": live.prior.sha(weights),
        "inputs": live.prior.sha(inputs),
        "arms": list(live.ARMS),
        "seeds": list(live.SEEDS),
    }
    x = _inputs(inputs)
    params = _parameters(name, weights)
    out.mkdir(parents=True, exist_ok=True)
    reader = live.prior.Live(name, model, out)
    arrays, seconds, audit = _infer(reader, x, params)
    if common["weights"] != live.prior.sha(weights) or common[
        "inputs"
    ] != live.prior.sha(inputs):
        raise ValueError("Inference inputs changed during prediction")
    full = {**common, **arrays}
    if not raw.exists():
        with raw.open("xb") as stream:
            np.savez_compressed(stream, **full)
    with np.load(raw, allow_pickle=False) as archive:
        if set(archive.files) != set(full):
            raise ValueError("Unexpected inference archive fields")
        for key, value in full.items():
            np.testing.assert_array_equal(archive[key], np.asarray(value), strict=True)
    digest = live.prior.sha(raw)
    if not stem.exists():
        doc = {
            **common,
            "live": audit,
            "seconds": seconds,
            "raw": digest,
            "peakRSS": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peakRSSUnit": "bytes" if sys.platform == "darwin" else "KiB",
        }
        payload = json.dumps(
            doc, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        with stem.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    else:
        previous = json.loads(stem.read_text(encoding="utf-8"))
        if (
            any(previous.get(k) != v for k, v in common.items())
            or previous["raw"] != digest
            or previous["live"]["revision"] != audit["revision"]
        ):
            raise ValueError("Live inference replay mismatch")
    return live.prior.sha(stem)


def main(argv=None):
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=live.RUN)
    for arg in ("model", "weights", "inputs", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("run", type=int, choices=RUNS)
    args = parser.parse_args(argv)
    with redirect_stdout(sys.stderr):
        digest = run(**vars(args))
    print(digest)


if __name__ == "__main__":
    main()
