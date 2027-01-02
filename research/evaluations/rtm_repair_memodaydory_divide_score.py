"""Audit the category gate, paired writes and matched direct controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_divide_check import check
from rtm_repair_memodaydory_repeat_score import diagnostics as previous_diagnostics
from rtm_repair_memodaydory_toggle_score import _close

DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17, 22, 23, 24, 25, 26)
CANDIDATE = 18


def diagnostics(raw):
    """Check the original paths, then independently replay each layer-42 edit."""
    prefix = dict(raw)
    for key in ("ns", "peak", "baseline", "scores"):
        arr = raw[key]
        shape = (27, 8, 4, 2) if key == "scores" else (27, 8)
        dtype = np.float32 if key == "scores" else np.int64
        if (
            arr.dtype != dtype
            or arr.shape != shape
            or not np.isfinite(arr).all()
            or (key != "scores" and (arr <= 0).any())
        ):
            raise ValueError("Invalid comparison data")
        prefix[key] = arr[:18]
    if (raw["baseline"] > raw["peak"]).any():
        raise ValueError("Inconsistent RSS")
    for key in ("vectors", "diag", "h42", "early"):
        arr = raw[key]
        if (
            arr.shape != (8, 8, 8, 6 if key == "diag" else 3072)
            or arr.dtype != np.float32
            or not np.isfinite(arr).all()
        ):
            raise ValueError("Invalid layer trace")
        prefix[key] = arr[:4]
    trace = previous_diagnostics(prefix)
    vec, diag, h = (raw[k].astype(float) for k in ("vectors", "diag", "h42"))
    shared = raw["shared"]
    norms = np.linalg.norm(raw["early"].astype(float), axis=-1)
    enabled = raw["signal"].repeat(2, axis=1)
    if (
        not np.array_equal(norms[4] > 0, enabled & ~raw["numeric"].repeat(2, axis=1))
        or norms[5:, ~enabled].any()
    ):
        raise ValueError("Incorrect type or gap mask")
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
        **trace,
        "earlyRows": (norms > 0).sum((1, 2)).tolist(),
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
        "improved": hits[c] >= hits[9] + 2 and bool((by[c] >= by[9]).all()),
        "moreCorrect": hits[c] > max(hits[0], hits[b]),
        "betterThanPrior": hits[c] > max(hits[i] for i in (6, 7, 8, 9, 19, 20, 21)),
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
    from rtm_repair_memodaydory_divide_run import ARMS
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
    from rtm_repair_memodaydory_divide_run import (
        FROZEN,
        QUESTIONS,
        WEIGHTS,
        expected,
        schedule,
    )

    path = folder / "divide.json"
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
    from rtm_repair_memodaydory_divide_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import design, targets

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
    base = folder.parent / "rtm-dory2-cpu-boundwrite-f154c418f" / "frozen.npz"
    with np.load(base, allow_pickle=False) as record:
        frozen = {
            key: record[key]
            for key in ("w7", "v7", "w10", "v10", "w12", "v12", "sigma")
        }
    audited = {
        "seal": digest,
        "trace": trace,
        "quantities": partitions(raw, yes, conflict, english),
        **check(raw, yes, conflict, english, order, saved, frozen),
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
