"""Blind scorecard, field masks, matched direct and switched-state controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_toggle_check import check

DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15)
CANDIDATE = 9


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def diagnostics(raw):
    """Independently check early write masks, layer 42 geometry and direct readout."""
    for key, shape in (
        ("scores", (16, 8, 4, 2)),
        ("vectors", (4, 8, 8, 3072)),
        ("diag", (4, 8, 8, 6)),
        ("early", (4, 8, 8, 3072)),
        ("h42", (4, 8, 8, 3072)),
    ):
        x = raw[key]
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid FP32 capture {key}")
    for key, shape in (
        ("lengths", (2, 8, 8)),
        ("isolatedLengths", (2, 8, 8)),
        ("briefLengths", (8, 8)),
        ("position", (8, 8)),
        ("spans", (8, 8, 2, 2)),
        ("ns", (16, 8)),
        ("peak", (16, 8)),
        ("baseline", (16, 8)),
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
    changed = raw["signal"]
    shared = raw["shared"]
    brief = raw["briefLengths"]
    rows = numeric.repeat(2, axis=1)
    if (
        any(a.shape != (8, 4) or a.dtype != np.bool_ for a in (shared, changed))
        or shared.sum() != 4
        or changed.sum() != 24
        or not np.array_equal(shared, numeric & ~changed)
        or not np.array_equal(brief[~rows], single[1, ~rows])
        or (brief[rows] >= single[1, rows]).any()
    ):
        raise ValueError("Bad short prompts or gate")
    norms = np.linalg.norm(raw["early"].astype(float), axis=-1)
    active = np.stack(
        (np.ones_like(changed), np.zeros_like(changed), changed, ~changed)
    ).repeat(2, axis=-1)
    if not np.array_equal(norms > 0, active):
        raise ValueError("Wrong initial write sites")
    x, y = h[:, :, ::2], h[:, :, 1::2]
    diff = (x - y) / 2
    length = np.linalg.norm(diff, axis=-1)
    cap = 0.05 * np.minimum(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1))
    gap = abs(diag[:, :, ::2, 0] - diag[:, :, 1::2, 0])
    gate = gap / (gap + np.log(3.0))
    gate[:, shared] = -1
    delta = (
        diff
        * np.minimum(1, cap / np.maximum(length, 1e-30))[..., None]
        * gate[..., None]
    )
    expected = np.stack([delta, -delta], axis=3).reshape(h.shape)
    _close(vec, expected)
    used = np.minimum(length, cap) * abs(gate)
    for i, value in enumerate(
        (gate, cap, length, used, used / np.maximum(cap, 1e-30)), 1
    ):
        _close(diag[:, :, :, i], value.repeat(2, axis=2))
    return {
        "fullTokens": lengths.sum((1, 2)).tolist(),
        "singleTokens": single.sum((1, 2)).tolist(),
        "briefTokens": int(brief.sum()),
        "earlyRows": active.sum((1, 2)).tolist(),
        "maxEarlyNorm": norms.max((1, 2)).tolist(),
        "maxDirectionError": float(abs(vec - expected).max()),
        "maxWriteFraction": diag[..., 5].max((1, 2)).tolist(),
        "cappedShared": (length[:, shared] > cap[:, shared]).sum(1).tolist(),
    }


def partitions(raw, yes, conflict, english):
    good = (raw["scores"] > 0) == yes
    numeric = raw["numeric"]
    changed = raw["signal"]
    result = {}
    for name, mask in (
        ("numeric", numeric),
        ("other", ~numeric),
        ("signal", changed),
        ("falseSignal", changed & ~conflict),
        ("noSignal", ~changed),
        ("conflict", conflict),
        ("same", ~conflict),
        ("en", english),
        ("ko", ~english),
        ("positive", yes),
        ("negative", ~yes),
    ):
        rows = mask if mask.ndim == 3 else np.repeat(mask[..., None], 2, axis=-1)
        hit = good[:, rows]
        result[name] = {
            "rows": int(rows.sum()),
            "hits": hit.sum(1).tolist(),
            "fixedByCandidate": (hit[CANDIDATE] & ~hit).sum(1).tolist(),
            "lostByCandidate": (~hit[CANDIDATE] & hit).sum(1).tolist(),
        }
    return result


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
        "betterThanPrior": hits[c] > max(hits[i] for i in (6, 8)),
        "source": hits[c] > hits[10],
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
    from rtm_repair_memodaydory_toggle_run import ARMS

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
    from rtm_repair_memodaydory_toggle_run import (
        FROZEN,
        QUESTIONS,
        WEIGHTS,
        expected,
        schedule,
    )

    path = folder / "toggle.json"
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
    from rtm_repair_memodaydory_toggle_prepare import TEST

    layout = design(TEST)[1]
    if not np.array_equal(raw["numeric"], layout // 2 % 2 == 0):
        raise ValueError("Unexpected assignment of numeric questions")
    # Reconstruct the observation independently, without using the answer keys.
    import re

    with np.load(folder / "questions.npz", allow_pickle=False) as reader:
        rows = reader["text"].tolist()
    flags = []
    for q, a, b in rows:
        pattern = r"[0-9]+ (?:ms|min|cm|s)(?![a-zA-Z])"
        left, right = (re.findall(pattern, t) for t in (a, b))
        if len(left) != 1 or len(right) != 1:
            raise ValueError("Invalid measurement")
        if any(c.isdigit() for c in q):
            flags.append(left != right)
        else:
            flags.append(re.sub(pattern, "<>", a) != re.sub(pattern, "<>", b))
    if not np.array_equal(raw["signal"], np.reshape(flags, (8, 4))):
        raise ValueError("Question mask replay failed")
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
        "quantities": partitions(raw, yes, conflict, english),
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
