"""Precommitted synthetic projection equivalence. No tool records or Dory weights."""

import gc
import json
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_shift_signal import propose
from rtm_repair_memodaydory_shift_stream import project

REG = "4b212e59a6189fd0692b33dca1c94974655aa48f"
WIDTH = 3072
BLOCK = 128
SEEDS = tuple(range(988201, 988209))
KINDS = ("independent", "same", "zero", "triple", "oneULP")
SCALARS = ("u", "g", "m", "d", "a", "b", "t", "target", "gain")
GATES = ("selected", "strong")
KEYS = (*SCALARS, *GATES, "delta")
THRESHOLD = 1e-10


def fixture(seed, kind):
    rng = np.random.default_rng(seed)
    p, h = rng.standard_normal((2, 8, WIDTH)).astype(np.float32)
    e = rng.choice([-1, 1], 8).astype(np.int8)

    def w(*shape):
        return rng.standard_normal(shape) / np.sqrt(5)

    weights = {
        "g": w(5 * WIDTH + 1),
        "ma": w(5 * WIDTH + 1, 2),
        "d": w(5 * WIDTH + 1),
        "read": w(7, WIDTH),
    }
    if kind == "same":
        h = p.copy()
    elif kind == "zero":
        p[0] = 0
    elif kind in ("triple", "oneULP"):
        p = rng.integers(1, 40, size=p.shape).astype(np.float32)
        h = 3 * p
        if kind == "oneULP":
            h[:, 0] = np.nextafter(h[:, 0], np.float32(np.inf))
    elif kind != "independent":
        raise ValueError(kind)
    return p, h, e, weights


def streaming(p, h, e, w, *, row_norm=False):
    out = project(p, h, e, w, block=BLOCK, row_norm=row_norm)
    scale = (out["length"] * out["gain"])[:, None]
    step = np.empty_like(h)
    for j in range(0, h.shape[1], BLOCK):
        part = slice(j, j + BLOCK)
        step[:, part] = scale * out["direction"][part]
    step[step == 0] = 0
    out["delta"] = step
    return out


def allocations(args, method=streaming):
    # Count only allocations visible to Python's tracer in this call.
    methods = (propose, method)
    for warm in methods:
        warm(*args)
    values = np.zeros((3, 2), dtype=np.int64)
    for rep in range(3):
        for k in (0, 1) if rep != 1 else (1, 0):
            gc.collect()
            if tracemalloc.is_tracing():
                raise RuntimeError("Require a private tracer")
            tracemalloc.start()
            try:
                result = methods[k](*args)
                values[rep, k] = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            del result
    return values


def metadata():
    return {
        "registration": REG,
        "width": WIDTH,
        "block": BLOCK,
        "seeds": list(SEEDS),
        "kinds": list(KINDS),
        "methods": ["dense", "stream"],
        "threshold": THRESHOLD,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "synthetic": True,
    }


def generate(seeds=SEEDS, method=streaming):
    result = {k: [] for k in KEYS}
    for kind in KINDS:
        for seed in seeds:
            args = fixture(seed, kind)
            left, right = propose(*args), method(*args)
            for k in KEYS:
                if left[k].dtype != right[k].dtype or left[k].shape != right[k].shape:
                    raise ValueError(k)
                result[k].append(np.stack((left[k], right[k])))
    return {
        k: np.stack(rows).reshape(len(KINDS), len(seeds), 2, *rows[0].shape[1:])
        for k, rows in result.items()
    }


def record(folder):
    peak = allocations(fixture(SEEDS[0], KINDS[0]))
    io.save(folder / "stream.json", metadata(), {**generate(), "peak": peak})


def analyze(data):
    rows = {}
    for i, kind in enumerate(KINDS):

        def pair(key, i=i):
            return data[key][i, :, 0], data[key][i, :, 1]

        errors = {}
        bits = {}
        for k in SCALARS:
            a, b = pair(k)
            errors[k] = float(np.max(abs(a - b)))
            bits[k] = int(np.sum((a > 0) != (b > 0)))
        a, b = pair("a")
        bits["magnitude"] = int(np.sum((a > 0.5) != (b > 0.5)))
        for k in GATES:
            a, b = pair(k)
            bits[k] = int(np.sum(a != b))
        a, b = pair("delta")
        changed = a.view(np.uint32) != b.view(np.uint32)
        rows[kind] = {
            "maxAbs": errors,
            "bitChanges": bits,
            "changedComponents": int(changed.sum()),
            "changedRows": int(changed.any(axis=-1).sum()),
            "stepMaxAbs": float(abs(a - b).max()),
            "scalarPass": bool(
                not any(bits.values()) and max(errors.values()) <= THRESHOLD
            ),
        }
    return {
        "rows": rows,
        "maxTracedBytes": data["peak"].tolist(),
        "equivalent": all(
            r["scalarPass"] and not r["changedComponents"] for r in rows.values()
        ),
        "modelMeasurement": False,
        "adoption": False,
    }


def score(folder, seal):
    path = folder / "stream.json"
    data = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **metadata(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Synthetic manifest mismatch")
    for k, fresh in generate().items():
        if (
            data[k].tobytes() != fresh.tobytes()
            or fresh.shape != data[k].shape
            or not np.isfinite(fresh).all()
        ):
            raise ArithmeticError("Failed replay " + k)
    result = analyze(data)
    print(json.dumps({**result, "rawSeal": seal}, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    mode, dest, *rest = sys.argv[1:]
    if mode == "record" and not rest:
        record(Path(dest))
    elif mode == "score" and len(rest) == 1:
        score(Path(dest), *rest)
    else:
        raise ValueError("Expected record or score")
