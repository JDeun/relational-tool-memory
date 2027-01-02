"""Read one remotely sealed Dory pulse capture and reproduce the registered checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import design, targets
from rtm_repair_memodaydory_pulse_check import check
from rtm_repair_memodaydory_pulse_prepare import TEST
from rtm_repair_memodaydory_pulse_run import (
    ARMS,
    QUESTIONS,
    WEIGHTS,
    expected,
    schedule,
)

DIRECT = (1, 2, 3)
CANDIDATE = 9


def diagnostics(raw):
    a = raw["diag"]
    vec = raw["last_vector"]
    trace = raw["trace_ns"]
    if (
        vec.ndim != 4
        or vec.shape[:3] != (2, 8, 8)
        or vec.shape[3] < 1
        or vec.dtype != np.float32
        or not np.isfinite(vec).all()
        or trace.shape != (12, 8)
        or trace.dtype != np.int64
        or (trace < 0).any()
        or (trace >= raw["ns"]).any()
        or trace[:5].any()
        or (trace[5:] <= 0).any()
    ):
        raise ValueError("Invalid vector or diagnostic clock")
    np.testing.assert_allclose(vec[0], vec[1], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        np.linalg.norm(vec.astype(float), axis=-1),
        a[8:10, ..., 1],
        atol=1e-6,
        rtol=1e-5,
    )
    pos = raw["position"]
    if (
        a.shape != (12, 8, 8, 5)
        or a.dtype != np.float32
        or not np.isfinite(a).all()
        or a[:5].any()
        or (a < 0).any()
        or (a[..., 0] > 1.00001).any()
        or pos.shape != (8, 8)
        or pos.dtype != np.int64
        or (pos <= 0).any()
        or (pos >= raw["lengths"] - 1).any()
        or (pos[:, ::2] != pos[:, 1::2]).any()
    ):
        raise ValueError("Incomplete or invalid intervention trace")
    np.testing.assert_array_equal(a[5:, ..., -1], np.broadcast_to(pos, (7, 8, 8)))
    np.testing.assert_array_equal(a[8, ..., 2], 0)
    np.testing.assert_allclose(a[8, ..., 3], a[8, ..., 1], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(a[8, ..., 1], a[9, ..., 1], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(a[9:11], a[10:12], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(a[6, ..., 2], a[7, ..., 2], atol=1e-6, rtol=1e-5)
    np.testing.assert_allclose(a[7, ..., 2], a[9, ..., 2], atol=1e-6, rtol=1e-5)
    if (a[..., 3] + 1e-5 < np.maximum(a[..., 1], a[..., 2])).any():
        raise ValueError("Inconsistent intervention energy")
    s = raw["scores"]
    # All extra score correction in the hybrid must be the original frozen X.
    np.testing.assert_allclose(s[11] - s[9], s[3] - s[0], atol=2e-5, rtol=1e-5)
    return {
        "maxComponentError": float(abs(vec[0] - vec[1]).max()),
        "traceSeconds": (trace.sum(1) / 1e9).tolist(),
        "nonzeroEvent": (a[..., 2] > 0).sum((1, 2)).tolist(),
        "nonzeroLast": (a[..., 1] > 0).sum((1, 2)).tolist(),
        "medianLast": np.median(a[..., 1], axis=(1, 2)).tolist(),
        "medianEvent": np.median(a[..., 2], axis=(1, 2)).tolist(),
        "maxCapFraction": a[..., 0].max((1, 2)).tolist(),
        "maxLastDiscrepancy": float(abs(a[8, ..., 1] - a[9, ..., 1]).max()),
        "maxHybridDiscrepancy": float(abs((s[11] - s[9]) - (s[3] - s[0])).max()),
        "changedFromBase": ((s > 0) != (s[0] > 0)).sum((1, 2, 3)).tolist(),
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
        "betterThanPrior": hits[c] > hits[4],
        "aboveLast": hits[c] > hits[8],
        "aboveReversed": hits[c] > hits[10],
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
        "hybridGain": hits[11] - hits[3],
        **gates,
        "superior": all(gates.values()),
    }


def detail(raw, yes, layout, primary, sentinel):
    from rtm_repair_memodaydory_breakdown import summarize
    from rtm_repair_memodaydory_overlap import compare
    from rtm_repair_memodaydory_revert import bound
    from rtm_repair_memodaydory_sentinelscore import (
        CAPTURE,
        audit_bootstrap,
        math,
        replay,
        source,
    )
    from rtm_repair_memodaydory_sentinelscore import (
        evaluate as cross,
    )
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
    ordered = good.reshape(12, 32, 2)[:, np.argsort(layout.ravel())].reshape(12, 64)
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
    path = folder / "pulse.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if (
        any(info.get(k) != v for k, v in expected().items())
        or io.sha(folder / "questions.npz") != QUESTIONS
        or io.sha(folder.parent / "rtm-dory2-cpu-mistake-db514a2a1" / "weights.npz")
        != WEIGHTS
        or not isinstance(info.get("layerIndex"), int)
        or info["layerIndex"] < 0
    ):
        raise ValueError("Changed protocol or physical inputs")
    trace = diagnostics(raw)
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
        **check(raw, yes, conflict, english, schedule(), saved),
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
