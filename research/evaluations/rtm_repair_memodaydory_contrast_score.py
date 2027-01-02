"""Post-seal scoring, independent verification and replay for 16 Dory paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_contrast_check import check

DIRECT = (1, 2, 3, 5, 12, 13, 14, 15)
CANDIDATE = 8


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def diagnostics(raw):
    """Check all contrast traces before joining the paired answers."""
    for key, shape in (
        ("scores", (16, 8, 4, 2)),
        ("vectors", (4, 8, 8, 3072)),
        ("diag", (5, 8, 8, 6)),
    ):
        x = raw[key]
        if x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid FP32 capture {key}")
    for key, shape in (
        ("spans", (8, 8, 2, 2)),
        ("position", (8, 8)),
        ("lengths", (8, 8)),
        ("ns", (16, 8)),
        ("peak", (16, 8)),
        ("baseline", (16, 8)),
    ):
        x = raw[key]
        if x.dtype != np.int64 or x.shape != shape or (x <= 0).any():
            raise ValueError(f"Invalid integer capture {key}")
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Inconsistent resident memory")
    pos, spans = raw["position"], raw["spans"]
    if (
        (spans[..., 0] > spans[..., 1]).any()
        or (spans[:, ::2, 0, 1] >= spans[:, ::2, 1, 0]).any()
        or (spans[..., 1] >= pos[..., None]).any()
        or (pos >= raw["lengths"] - 1).any()
        or not np.array_equal(spans[:, ::2], spans[:, 1::2, ::-1])
        or not np.array_equal(pos[:, ::2], pos[:, 1::2])
    ):
        raise ValueError("Inconsistent paired spans or source choice")

    # Diagnostics for paths 8 through 12. Path 9 is at a different depth.
    diag = raw["diag"].astype(np.float64)
    vec = raw["vectors"].astype(np.float64)
    probe, gate, cap, length, written, ratio = np.moveaxis(diag, -1, 0)
    if (diag[..., 1:] < 0).any() or (gate > 1).any() or (ratio > 1.00001).any():
        raise ValueError("Invalid contrast gate or residual budget")
    for j in (2, 3, 4):
        _close(probe[j], probe[0])
        _close(cap[j], cap[0])
        _close(length[j], length[0])
    _close(diag[3], diag[0])
    _close(diag[4], diag[0])
    # A and B have different probe margins but share every scalar control.
    _close(diag[:, :, ::2, 1:], diag[:, :, 1::2, 1:])
    gap = np.abs(probe[:, :, ::2] - probe[:, :, 1::2])
    expected_gate = np.repeat(gap / (gap + np.log(3.0)), 2, axis=2)
    expected_gate[2] = 1
    expected_written = expected_gate * np.minimum(cap, length)
    expected_ratio = expected_written / np.maximum(cap, 1e-30)
    _close(gate, expected_gate)
    _close(written, expected_written)
    _close(ratio, expected_ratio)
    _close(np.linalg.norm(vec, axis=-1), written[[0, 2, 3, 4]])

    # Vectors for paths 8, 10, 11, 12, in that order. A norm alone cannot
    # distinguish a reversed write or a rotation at the same length.
    _close(vec[:, :, ::2], -vec[:, :, 1::2])
    gated = vec[1] * gate[0, ..., None]
    for expected in (vec[3], -vec[2], gated):
        _close(vec[0], expected)

    # Each score-only direct control must use its own frozen input margins.
    scores = raw["scores"]
    source = scores[[0, 2, 1]].astype(np.float64)
    difference = source - source[..., ::-1]
    size = np.abs(difference)
    direct = source + 0.5 * (size / (size + np.log(3.0))) * difference
    _close(scores[13:16], direct)

    return {
        "paths": list(range(8, 13)),
        "vectorArms": [8, 10, 11, 12],
        "maxComponentError": float(abs(vec[0] - vec[3]).max()),
        "maxReverseError": float(abs(vec[0] + vec[2]).max()),
        "maxScaleError": float(abs(vec[0] - gated).max()),
        "maxAntisymmetryError": float(abs(vec[:, :, ::2] + vec[:, :, 1::2]).max()),
        "maxGateError": float(abs(gate - expected_gate).max()),
        "maxLengthError": float(abs(written - expected_written).max()),
        "maxFractionError": float(abs(ratio - expected_ratio).max()),
        "maxDirectError": float(abs(scores[13:16] - direct).max()),
        "medianGate": np.median(gate, axis=(1, 2)).tolist(),
        "medianProbeGap": np.median(gap, axis=(1, 2)).tolist(),
        "minCapFraction": ratio.min((1, 2)).tolist(),
        "maxCapFraction": ratio.max((1, 2)).tolist(),
        "medianRawLength": np.median(length, axis=(1, 2)).tolist(),
        "medianWritten": np.median(written, axis=(1, 2)).tolist(),
        "clipped": (length > cap).sum((1, 2)).tolist(),
        "nonzero": (written > 0).sum((1, 2)).tolist(),
        "changedFromBase": ((scores > 0) != (scores[0] > 0)).sum((1, 2, 3)).tolist(),
        "differentMargin": (scores != scores[0]).sum((1, 2, 3)).tolist(),
    }


def evaluate(raw, yes, conflict, english):
    good = (raw["scores"] > 0) == yes

    def parts(mask, a=good):
        return np.column_stack([a[:, m].sum((1, 2)) for m in (mask, ~mask)])

    by = parts(conflict)
    hits = by.sum(1).tolist()
    ns = raw["ns"]
    total = [sum(map(int, row)) for row in ns]
    peak = raw["peak"].max(1).tolist()
    b = min(DIRECT, key=lambda i: (-hits[i], total[i], i))
    c = CANDIDATE
    gates = {
        "improved": hits[c] >= hits[7] + 2 and bool((by[c] >= by[7]).all()),
        "moreCorrect": hits[c] > max(hits[0], hits[b]),
        "betterThanPrior": hits[c] > max(hits[4], hits[6]),
        "source": hits[c] > max(hits[10], hits[11]),
        "cost": min(hits[c], hits[b]) > 0
        and 20 * total[c] * hits[b] <= 21 * total[b] * hits[c]
        and 20 * peak[c] <= 21 * peak[b],
    }
    return {
        "hits": hits,
        "byType": by.tolist(),
        "language": parts(english).tolist(),
        "corrected": parts(conflict, good & ~good[0]).tolist(),
        "harmed": parts(conflict, ~good & good[0]).tolist(),
        "seconds": [t / 1e9 for t in total],
        "perCorrect": [
            t / (h * 1e9) if h else None for t, h in zip(total, hits, strict=True)
        ],
        "medianSeconds": (np.median(ns, axis=1) / 1e9).tolist(),
        "p95Seconds": (np.quantile(ns, 0.95, axis=1) / 1e9).tolist(),
        "minSeconds": (ns.min(1) / 1e9).tolist(),
        "maxSeconds": (ns.max(1) / 1e9).tolist(),
        "peakMiB": [p / 2**20 for p in peak],
        "extraMiB": ((raw["peak"] - raw["baseline"]).max(1) / 2**20).tolist(),
        "bestDirect": b,
        **gates,
        "superior": all(gates.values()),
    }


def detail(raw, yes, layout, primary, sentinel):
    from rtm_repair_memodaydory_breakdown import summarize
    from rtm_repair_memodaydory_contrast_run import ARMS
    from rtm_repair_memodaydory_overlap import compare
    from rtm_repair_memodaydory_revert import bound
    from rtm_repair_memodaydory_sentinelscore import (
        CAPTURE,
        audit_bootstrap,
        math,
        replay,
        source,
    )
    from rtm_repair_memodaydory_sentinelscore import evaluate as cross
    from rtm_repair_memodaydory_swap import evaluate as paired

    s = raw["scores"]
    c = CANDIDATE
    good = (s > 0) == yes
    b = primary["bestDirect"]
    costs = summarize(good.sum((2, 3)), raw["ns"], raw["peak"], c, DIRECT)
    if b != costs["bestDirect"] or primary["cost"] != costs["full"]["pass"]:
        raise ArithmeticError("Resource discrepancy")
    by = paired(s, yes, layout)
    gains = compare(s, yes, layout, c)
    if by["hits"] != primary["hits"] or gains["hits"] != primary["hits"]:
        raise ArithmeticError("Paired discrepancy")
    ordered = good.reshape(len(s), 32, 2)[:, np.argsort(layout.ravel())].reshape(
        len(s), 64
    )
    oracle = bound(ordered[0], ordered[c], primary["hits"][b])
    bank = source.load(sentinel, CAPTURE)
    joined = cross(bank, s, yes)
    return {
        "arms": list(ARMS),
        "resource": costs,
        "paired": by,
        "relative": gains,
        "reversion": oracle,
        "capture": CAPTURE,
        "models": joined,
        "replay": replay.verify(bank),
        "crossing": math.verify(bank, primary["byType"], joined),
        "bootstrap": audit_bootstrap(bank, joined),
    }


def report(command, folder, digest):
    from rtm_repair_memodaydory_contrast_run import (
        FROZEN,
        QUESTIONS,
        WEIGHTS,
        expected,
        schedule,
    )

    path = folder / "contrast.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    order = schedule()
    if (
        any(info.get(k) != v for k, v in expected().items())
        or not isinstance(info.get("torch"), str)
        or not info["torch"]
        or io.sha(folder / "questions.npz") != QUESTIONS
        or io.sha(folder.parent / "rtm-dory2-cpu-mistake-db514a2a1" / "weights.npz")
        != WEIGHTS
        or io.sha(folder.parent / "rtm-dory2-cpu-boundwrite-f154c418f" / "frozen.npz")
        != FROZEN
        or raw["order"].dtype != np.int64
        or not np.array_equal(raw["order"], order)
    ):
        raise ValueError("Changed protocol, physical inputs or schedule")
    trace = diagnostics(raw)
    from rtm_repair_memodaydory_contrast_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import design, targets

    yes, conflict, english = targets(TEST)
    primary = evaluate(raw, yes, conflict, english)
    if command == "score":
        return primary
    saved = json.loads((folder / "scores.json").read_text())
    if primary != saved:
        raise ValueError("Scorecard mismatch")
    audited = {
        "seal": digest,
        "trace": trace,
        **check(raw, yes, conflict, english, order, saved),
    }
    if command == "verify":
        return audited
    if (
        command != "detail"
        or json.loads((folder / "check.json").read_text()) != audited
    ):
        raise ValueError("Need independent verification first")
    return {
        "seal": digest,
        **detail(
            raw, yes, design(TEST)[1], saved, io.ROOT / "rtm-dory2-sentinel-ce0b7ded4"
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["score", "verify", "detail"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.action, args.folder, args.digest),
            allow_nan=False,
            sort_keys=True,
        )
    )
