"""Representation-level recovery for a single opposite FP32 endpoint update."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "eb213e85ed992845ed24d60d10cbf4d46cff453c"
META = {
    "registration": REG,
    "pairs": 32,
    "width": 3072,
    "seed": 980201,
    "exponents": [-6, -12, -24, -26],
    "bitorder": "little",
    "dtype": "float32",
}


def inputs():
    rng = np.random.Generator(np.random.PCG64(META["seed"]))
    n, d = META["pairs"], META["width"]

    def mantissa(shape):
        sign = 2 * rng.integers(2, size=shape) - 1
        return np.ldexp(
            (sign * rng.integers(1 << 23, 1 << 24, size=shape)).astype(np.float32), -23
        )

    a = mantissa((n, 2, d))
    x = np.ldexp(a, rng.integers(-6, 1, size=a.shape, dtype=np.int32))
    exp = np.repeat(np.asarray(META["exponents"], np.int32), 8)
    step = np.ldexp(mantissa((n, d)), exp[:, None])
    return x, step


def _validate(x, step):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 3
        or not x.size
        or x.shape[1] != 2
        or x.shape[2] % 8
        or not isinstance(step, np.ndarray)
        or step.shape != x[:, 0].shape
        or any(v.dtype != np.float32 or not np.isfinite(v).all() for v in (x, step))
    ):
        raise ValueError("Expected finite FP32 endpoint pairs and one step per pair")


def _apply(x, step):
    _validate(x, step)
    out = np.empty_like(x)
    with np.errstate(over="raise", invalid="raise"):
        np.add(x[:, 0], step, out=out[:, 0])
        np.subtract(x[:, 1], step, out=out[:, 1])
    return out


def apply(x, step):
    written = _apply(x, step)
    naive = _apply(written, -step)
    bad = naive.view(np.uint32) != x.view(np.uint32)
    return written, naive, np.packbits(bad, axis=-1, bitorder="little"), x[bad]


def restore(written, step, mask, saved):
    """Trusted record, unchanged endpoints since the edit, and no later updates."""
    out = _apply(written, -step)
    if (
        not isinstance(mask, np.ndarray)
        or mask.dtype != np.uint8
        or mask.shape != (*out.shape[:2], out.shape[-1] // 8)
        or not isinstance(saved, np.ndarray)
        or saved.dtype != np.float32
        or saved.ndim != 1
        or not np.isfinite(saved).all()
    ):
        raise ValueError("Invalid saved representation")
    use = np.unpackbits(mask, axis=2, bitorder="little").astype(bool)
    if use.sum() != len(saved):
        raise ValueError("Incorrect saved element count")
    out[use] = saved
    return out


def capture(folder):
    x, step = inputs()
    written, naive, mask, saved = apply(x, step)
    io.save(
        folder / "undo.json",
        META,
        dict(
            zip(
                ("x", "step", "written", "naive", "mask", "saved"),
                (x, step, written, naive, mask, saved),
                strict=True,
            )
        ),
    )


def summarize(x, step, written, naive, mask):
    bad = x.view(np.uint32) != naive.view(np.uint32)
    count = bad.sum((1, 2))
    delta = written.astype(np.float64) - x.astype(np.float64)
    drift = delta.sum(1)
    ratio = np.linalg.norm(step.astype(float), axis=1) / np.linalg.norm(
        x.astype(float), axis=2
    ).min(1)
    if (ratio > 0.05).any():
        raise ArithmeticError("Shared write limit exceeded")
    corrections = mask.nbytes + 4 * int(count.sum())
    return {
        "pairs": len(x),
        "zeroChange": int((delta == 0).sum()),
        "driftPairs": int((drift != 0).any(1).sum()),
        "driftCoordinates": int((drift != 0).sum()),
        "maxDrift": float(abs(drift).max()),
        "lost": int(count.sum()),
        "lostPairs": int((count > 0).sum()),
        "maxReverseError": float(np.max(abs(x.astype(float) - naive.astype(float)))),
        "maxRatio": float(ratio.max()),
        "snapshotBytes": x.nbytes,
        "correctionBytes": corrections,
        "stepAndCorrectionBytes": step.nbytes + corrections,
    }


def audit(folder, seal):
    from rtm_repair_memodaydory_undo_check import verify

    path = folder / "undo.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    } or set(raw) != {"x", "step", "written", "naive", "mask", "saved"}:
        raise ValueError("Wrong FP32 audit")
    x, step = inputs()
    for name, a in (("x", x), ("step", step)):
        np.testing.assert_array_equal(a, raw[name], strict=True)
    if not verify(**raw):
        raise ArithmeticError("Independent FP32 replay failed")
    written, naive, mask, saved = [
        raw[k] for k in ("written", "naive", "mask", "saved")
    ]
    result = restore(written, step, mask, saved)
    if result.tobytes() != x.tobytes():
        raise ArithmeticError("Recovery failed")

    def summary(index):
        return summarize(*(v[index] for v in (x, step, written, naive, mask)))

    return {
        "registration": REG,
        "seal": seal,
        "restored": True,
        "verified": True,
        "total": summary(slice(None)),
        "byExponent": {
            str(k): summary(slice(i * 8, (i + 1) * 8))
            for i, k in enumerate(META["exponents"])
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_subparsers(dest="mode", required=True)
    for name in ("capture", "audit"):
        sub = modes.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name == "audit":
            sub.add_argument("seal")
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        print(
            json.dumps(audit(args.folder, args.seal), allow_nan=False, sort_keys=True)
        )
