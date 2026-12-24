"""Post-seal scoring, independent verification and replay for 30 Dory paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_holdback_check import check

DIRECT = (1, 2, 3, 5, 13, 14, 17, 18, 19, 20, 21, 22, 27, 28, 29)
CANDIDATE = 24


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def diagnostics(raw):
    """Validate all previous paths and use the new state snapshots to check direction."""
    from rtm_repair_memodaydory_isolate_score import diagnostics as original

    prev = dict(raw)
    for key, shape in (
        ("scores", (30, 8, 4, 2)),
        ("vectors", (13, 8, 8, 3072)),
        ("diag", (13, 8, 8, 6)),
        ("h42", (5, 8, 8, 3072)),
    ):
        x = raw[key]
        if x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"Invalid FP32 capture {key}")
    for key in ("ns", "baseline", "peak"):
        a = raw[key]
        if a.dtype != np.int64 or a.shape != (30, 8) or (a <= 0).any():
            raise ValueError(f"Invalid resource capture {key}")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Invalid peak")
    for key in ("scores", "ns", "baseline", "peak"):
        prev[key] = raw[key][:24]
    for key in ("vectors", "diag"):
        prev[key] = raw[key][:8]
    trace = original(prev)
    a = raw["h42"].astype(float)
    vec = raw["vectors"].astype(float)
    diag = raw["diag"].astype(float)
    for j, k in ((0, 2), (1, 3), (1, 4)):
        _close(a[j], a[k])
    for j, k in enumerate((1, 2, 1, 2, 2), 8):
        _close(diag[j], diag[k])
        _close(vec[j], -vec[k] if j == 10 else vec[k])
    # Half-difference in the recorded hidden-state basis; recompute the
    # cap using both full norms rather than trusting stored lengths.
    x, y = a[:, :, ::2], a[:, :, 1::2]
    diff = (x - y) * 0.5
    length = np.linalg.norm(diff, axis=-1)
    limit = 0.05 * np.minimum(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1))
    probes = diag[8:, :, :, 0]
    gap = np.abs(probes[:, :, ::2] - probes[:, :, 1::2])
    gate = gap / (gap + np.log(3))
    change = (
        diff
        * np.minimum(1, limit / np.maximum(length, 1e-30))[..., None]
        * gate[..., None]
    )
    change[2] *= -1
    expected = np.stack([change, -change], axis=3).reshape(a.shape)
    _close(vec[8:], expected)
    for k, value in enumerate((gate, limit, length), 1):
        _close(diag[8:, :, :, k], np.repeat(value, 2, axis=2))
    scores = raw["scores"].astype(float)
    bound = scores[27] + (scores[20] - scores[14])
    # Compare the two increments, allowing one half-ULP at each stored sum.
    error = abs(scores[28] - bound)
    rounding = (
        sum(np.abs(np.spacing(raw["scores"][j])).astype(float) for j in (20, 28)) * 0.5
    )
    if np.any(error > rounding + 1e-6 + 1e-5 * abs(bound)):
        raise AssertionError("Unexpected readout plus direct correction")
    base = scores[[0, 2, 14, 19, 20]]
    gap = base - base[..., ::-1]
    moved = base + 0.5 * np.abs(gap) / (np.abs(gap) + np.log(3)) * gap
    _close(scores[[13, 18, 21, 22, 29]], moved)
    sign = (scores[[13, 18, 21, 22, 29]] > 0) != (moved > 0)
    return {
        "original": trace,
        "paths": [24, 25, 26, 27, 28],
        "maxDirectionError": float(abs(vec[8:] - expected).max()),
        "maxBoundError": float(error.max()),
        "maxBoundRounding": float(rounding.max()),
        "boundChangesAtZero": int(((scores[28] > 0) != (bound > 0)).sum()),
        "maxAmplificationError": float(abs(scores[29] - moved[-1]).max()),
        "amplificationChangesAtZero": int(sign.sum()),
        "maxWritten": diag[8:, :, :, 4].max(axis=(1, 2)).tolist(),
        "changedFromImmediate": ((scores > 0) != (scores[8] > 0))
        .sum((1, 2, 3))
        .tolist(),
        "changedFromLate": ((scores > 0) != (scores[24] > 0)).sum((1, 2, 3)).tolist(),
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
        "improved": hits[c] >= hits[8] + 2 and bool((by[c] >= by[8]).all()),
        "moreCorrect": hits[c] > max(hits[0], hits[b]),
        "betterThanPrior": hits[c] > max(hits[4], hits[6], hits[7], hits[10]),
        "source": hits[c] > max(hits[j] for j in (9, 11, 12, 15, 16, 23, 25, 26)),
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
    from rtm_repair_memodaydory_holdback_run import ARMS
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
    from rtm_repair_memodaydory_holdback_run import (
        FROZEN,
        QUESTIONS,
        WEIGHTS,
        expected,
        schedule,
    )

    path = folder / "holdback.json"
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
    from rtm_repair_memodaydory_holdback_prepare import TEST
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
