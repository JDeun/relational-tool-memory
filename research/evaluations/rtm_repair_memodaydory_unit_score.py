"""Post-seal scoring, independent verification and replay for 22 Dory paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_unit_check import check

DIRECT = (1, 7, 8, 9, 10, 11, 12, 18, 19, 20, 21)
CANDIDATE = 16


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def diagnostics(raw):
    """Independently check normalization geometry, delayed edits and direct readout."""
    for key, shape in (
        ("scores", (22, 8, 4, 2)),
        ("vectors", (12, 8, 8, 3072)),
        ("diag", (12, 8, 8, 6)),
        ("h42", (8, 8, 8, 3072)),
    ):
        x = raw[key]
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid FP32 capture {key}")
    for key, shape in (
        ("lengths", (2, 8, 8)),
        ("isolatedLengths", (2, 8, 8)),
        ("position", (8, 8)),
        ("spans", (8, 8, 2, 2)),
        ("ns", (22, 8)),
        ("peak", (22, 8)),
        ("baseline", (22, 8)),
    ):
        x = raw[key]
        if x.shape != shape or x.dtype != np.int64 or (x <= 0).any():
            raise ValueError(f"Invalid integer capture {key}")
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Inconsistent RSS")
    numeric = raw["numeric"]
    if numeric.shape != (8, 4) or numeric.dtype != np.bool_ or numeric.sum() != 16:
        raise ValueError("Expected sixteen numeric questions")
    spans = raw["spans"]
    pos = raw["position"]
    lengths = raw["lengths"]
    single = raw["isolatedLengths"]
    if (
        (spans[..., 0] > spans[..., 1]).any()
        or (spans[:, ::2, 0, 1] >= spans[:, ::2, 1, 0]).any()
        or (spans[..., 1] >= pos[..., None]).any()
        or (pos >= lengths - 1).any()
        or not np.array_equal(spans[:, ::2], spans[:, 1::2, ::-1])
        or not np.array_equal(pos[:, ::2], pos[:, 1::2])
        or not np.array_equal(
            lengths[0][~numeric.repeat(2, axis=1)],
            lengths[1][~numeric.repeat(2, axis=1)],
        )
    ):
        raise ValueError("Invalid prompt geometry")
    header = spans[:, ::2, 0, 0]
    tail = lengths[:, :, ::2] - 1 - spans[:, ::2, 1, 1]
    body = spans[:, :, 0, 1] - spans[:, :, 0, 0] + 1
    if (single >= lengths).any() or not np.array_equal(
        single, body + (header + tail).repeat(2, axis=2)
    ):
        raise ValueError("Invalid selected token counts")
    vec = raw["vectors"].astype(float)
    diag = raw["diag"].astype(float)
    h = raw["h42"].astype(float)
    idx = [2, 3, 4, 5, 8, 9, 10, 11]
    for t in (0, 6):
        for i in (1, 2, 4, 5):
            base = t + (0 if i < 3 else 3)
            _close(diag[t + i], diag[base])
            _close(vec[t + i], vec[base])
    for t in (0, 4):
        _close(h[t + 1], h[t + 2])
        _close(h[t + 1], h[t + 3])
    x, y = h[:, :, ::2], h[:, :, 1::2]
    diff = 0.5 * (x - y)
    length = np.linalg.norm(diff, axis=-1)
    cap = 0.05 * np.minimum(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1))
    probe = diag[idx, :, :, 0]
    gap = abs(probe[:, :, ::2] - probe[:, :, 1::2])
    gate = gap / (gap + np.log(3.0))
    delta = (
        diff
        * np.minimum(1, cap / np.maximum(length, 1e-30))[..., None]
        * gate[..., None]
    )
    expected = np.stack([delta, -delta], axis=3).reshape(h.shape)
    _close(vec[idx], expected)
    used = np.minimum(length, cap) * gate
    for i, value in enumerate(
        (gate, cap, length, used, used / np.maximum(cap, 1e-30)), 1
    ):
        _close(diag[idx, :, :, i], value.repeat(2, axis=2))
    if (diag[..., 1:] < 0).any() or (diag[..., 5] > 1.00001).any():
        raise ValueError("Invalid gate or write")
    s = raw["scores"].astype(float)
    bound = s[[7, 18]] + (s[[9, 20]] - s[[1, 12]])
    error = abs(s[[8, 19]] - bound)
    rounding = (
        sum(abs(np.spacing(raw["scores"][j])).astype(float) for j in ([9, 20], [8, 19]))
        * 0.5
    )
    if np.any(error > rounding + 1e-6 + 1e-5 * abs(bound)):
        raise AssertionError("Inconsistent bounded X increments")
    source = s[[9, 20]]
    gap = source - source[..., ::-1]
    moved = source + 0.5 * abs(gap) / (abs(gap) + np.log(3)) * gap
    _close(s[[10, 21]], moved)
    changed = (s[:11] > 0) != (s[11:] > 0)
    return {
        "fullTokens": lengths.sum((1, 2)).tolist(),
        "singleTokens": single.sum((1, 2)).tolist(),
        "maxDirectionError": float(abs(vec[idx] - expected).max()),
        "maxBoundError": float(error.max()),
        "maxBoundRounding": float(rounding.max()),
        "maxAmplificationError": float(abs(s[[10, 21]] - moved).max()),
        "boundChangesAtZero": int(((s[[8, 19]] > 0) != (bound > 0)).sum()),
        "amplificationChangesAtZero": int(((s[[10, 21]] > 0) != (moved > 0)).sum()),
        "unchangedPromptMaxShift": float(
            abs(s[11:, ~numeric] - s[:11, ~numeric]).max()
        ),
        "changedByType": np.stack(
            [changed[:, m].sum((1, 2)) for m in (numeric, ~numeric)], axis=1
        ).tolist(),
        "changedFromCandidate": ((s > 0) != (s[CANDIDATE] > 0)).sum((1, 2, 3)).tolist(),
    }


def partitions(raw, yes):
    good = (raw["scores"] > 0) == yes
    numeric = raw["numeric"]

    def parts(values):
        return np.stack(
            [values[:, m].sum((1, 2)) for m in (numeric, ~numeric)], axis=1
        ).tolist()

    return {
        "hits": parts(good),
        "fixed": parts(good[11:] & ~good[:11]),
        "lost": parts(~good[11:] & good[:11]),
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
        "improved": hits[c] >= hits[5] + 2 and bool((by[c] >= by[5]).all()),
        "moreCorrect": hits[c] > max(hits[0], hits[b]),
        "betterThanPrior": hits[c] > max(hits[2], hits[3], hits[4], hits[6]),
        "source": hits[c] > max(hits[j] for j in (13, 14, 15, 17)),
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
    from rtm_repair_memodaydory_unit_run import ARMS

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
    from rtm_repair_memodaydory_unit_run import (
        FROZEN,
        QUESTIONS,
        WEIGHTS,
        expected,
        schedule,
    )

    path = folder / "unit.json"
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
    from rtm_repair_memodaydory_mistake_prepare import design, targets
    from rtm_repair_memodaydory_unit_prepare import TEST

    layout = design(TEST)[1]
    if not np.array_equal(raw["numeric"], layout // 4 % 2 == layout // 2 % 2):
        raise ValueError("Unexpected assignment of numeric questions")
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
        "quantities": partitions(raw, yes),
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
        **detail(raw, yes, layout, saved, io.ROOT / "rtm-dory2-sentinel-ce0b7ded4"),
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
