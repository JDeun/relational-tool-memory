"""Post-seal local restoration of actual FP32 state edits. No continuation replay."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_undo_codec import decode, encode

REGISTRATION = "f26887e125c723b90c6bacf4b67b1d4ff4bfd18e"
ARMS = ("write", "reverse", "reapply")


def _bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def regenerate(amplitude, level, reverse):
    """Match original FP64 multiplication, then sign, then FP32 conversion."""
    if (
        level.ndim != 2
        or level.shape[0] != 4
        or not level.shape[1]
        or amplitude.shape != (8,)
        or level.dtype != np.float64
        or amplitude.dtype != np.float64
        or not np.isfinite(amplitude).all()
        or not np.isfinite(level).all()
    ):
        raise ValueError("Invalid direction or amplitude")
    lengths = np.array([np.linalg.norm(row) for row in level])
    if (
        not np.isfinite(lengths).all()
        or (lengths < np.sqrt(np.finfo(float).tiny)).any()
    ):
        raise ValueError("Invalid direction norm")
    proposal = amplitude[:, None] * (level / lengths[:, None]).repeat(2, axis=0)
    return (-proposal if reverse else proposal).astype(np.float32)


def _move(h, d):
    return np.where(d != 0, h + d, h)


def cycle(source, post, delta):
    """Emit the packed dimensions and a repaired state derived from post and delta."""
    if (
        any(
            x.shape != source.shape or x.dtype != np.float32 or not np.isfinite(x).all()
            for x in (source, post, delta)
        )
        or source.ndim != 2
        or source.shape[0] != 8
    ):
        raise ValueError("Invalid FP32 states")
    candidate = _move(post, -delta)
    mismatch = source.view(np.uint32) != candidate.view(np.uint32)
    difference = source.view(np.uint32)[mismatch].astype(np.int64) - candidate.view(
        np.uint32
    )[mismatch].astype(np.int64)
    n = len(difference)
    escapes = int((abs(difference) != 1).sum())
    bitmap = (source.size + 7) // 8
    tag = (n + 3) // 4
    record = encode(source, candidate)
    if len(record) != bitmap + tag + 4 * escapes:
        raise ArithmeticError("Unexpected payload size")
    repaired = decode(candidate, record)
    reapplied = _move(repaired, delta)
    twice = decode(_move(reapplied, -delta), record)
    return repaired, {
        "writtenRows": int(
            (post.view(np.uint32) != source.view(np.uint32)).any(1).sum()
        ),
        "residualRows": int(mismatch.any(1).sum()),
        "residualWords": n,
        "neighborWords": n - escapes,
        "escapeWords": escapes,
        "bitmapBytes": bitmap,
        "tagBytes": tag,
        "escapeBytes": 4 * escapes,
        "packedBytes": len(record),
        "previousBytes": bitmap + 4 * n,
        "naiveExact": n == 0,
        "postExact": _bits(post, _move(source, delta)),
        "restoredExact": _bits(repaired, source),
        "reappliedExact": _bits(reapplied, post),
        "secondUndoExact": _bits(twice, source),
    }


def summarize(records, delta_bytes, amplitude_bytes, direction_bytes):
    if len(records) != 8:
        raise ValueError("Expected eight physical batches")
    flags = (
        "postExact",
        "restoredExact",
        "reappliedExact",
        "secondUndoExact",
        "signalsExact",
    )
    exact = all(all(r[k] for k in flags) for r in records)
    regen = all(r["regeneratedExact"] for r in records)
    names = (
        "writtenRows",
        "residualRows",
        "residualWords",
        "neighborWords",
        "escapeWords",
        "bitmapBytes",
        "tagBytes",
        "escapeBytes",
        "packedBytes",
        "previousBytes",
    )
    counts = {k: sum(r[k] for r in records) for k in names}
    size = counts["packedBytes"]
    return {
        **counts,
        "exact": exact,
        "regeneratedExact": regen,
        "smaller": size < counts["previousBytes"],
        "deltaBytes": delta_bytes,
        "amplitudeBytes": amplitude_bytes,
        "expandedLevelBytes": direction_bytes,
        "previousWithDelta": counts["previousBytes"] + delta_bytes,
        "withDelta": size + delta_bytes,
        "withExistingDirections": size + amplitude_bytes if regen else None,
        "withSeparateDirections": size + amplitude_bytes + direction_bytes
        if regen
        else None,
        "batches": records,
    }


def check(z, params, arm):
    from rtm_repair_memodaydory_field_forward import _proposal

    if arm not in ARMS:
        raise ValueError("Expected a physical write")
    records = []
    for b in range(8):
        v = {k: x[b] for k, x in z.items()}
        p = {k: x[b] for k, x in params.items()}
        repaired, record = cycle(v["source"], v["post"], v["delta"])
        before, _ = _proposal(v["earlier"], v["source"], p)
        after, _ = _proposal(v["earlier"], repaired, p)
        record["signalsExact"] = all(_bits(before[k], after[k]) for k in before)
        record["regeneratedExact"] = _bits(
            v["delta"], regenerate(v["amplitude"], p["level"], arm == "reverse")
        )
        records.append(record)
    return summarize(
        records, z["delta"].nbytes, z["amplitude"].nbytes, params["level"].nbytes
    )


def report(folder, seal):
    prior = json.loads((folder / "joint_floor.json").read_text())
    if prior.get("seal") != seal:
        raise ValueError("Missing or mismatched work-count receipt")
    from rtm_repair_memodaydory_field_score import load, run
    from rtm_repair_memodaydory_joint_floor import report as bounds

    if bounds(folder, seal) != prior:
        raise ValueError("Reproduce prior checks first")
    z = load(folder, seal)
    params = run.load_params(folder)
    plans = {}
    for i, plan in enumerate(run.PLANS):
        key = str(plan[1])
        p = {k: x[i] for k, x in params.items()}
        arms = {}
        for arm in ARMS:
            row = {k: x[i, run.ARMS.index(arm)] for k, x in z.items()}
            arms[arm] = check(row, p, arm)
        plans[key] = {
            "parityPassed": prior["plans"][key]["parityPassed"],
            "arms": arms,
            "passed": prior["plans"][key]["parityPassed"]
            and all(r["exact"] and r["smaller"] for r in arms.values()),
        }
    return {
        "registration": REGISTRATION,
        "seal": seal,
        "plans": plans,
        "trainingOnly": True,
        "freshContinuation": False,
        "correctionSavings": all(p["passed"] for p in plans.values()),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
