"""Replication audit with two additional frozen direct controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_repeat_check import check
from rtm_repair_memodaydory_toggle_score import diagnostics as previous_diagnostics
from rtm_repair_memodaydory_toggle_score import partitions

DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17)
CANDIDATE = 9


def diagnostics(raw):
    subset = dict(raw)
    for key, shape, dtype in (
        ("scores", (18, 8, 4, 2), np.float32),
        ("ns", (18, 8), np.int64),
        ("baseline", (18, 8), np.int64),
        ("peak", (18, 8), np.int64),
    ):
        x = raw[key]
        if (
            x.shape != shape
            or x.dtype != dtype
            or not np.isfinite(x).all()
            or (key != "scores" and (x <= 0).any())
        ):
            raise ValueError("Invalid replication dimensions or measurements")
        subset[key] = x[:16]
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Invalid replication RSS")
    trace = previous_diagnostics(subset)
    s = raw["scores"]
    shift = s[2] + np.float32(0.4)
    np.testing.assert_array_equal(s[16], shift)
    np.testing.assert_array_equal(
        s[17], np.where(raw["signal"][..., None], shift, s[2])
    )
    return trace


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
    from rtm_repair_memodaydory_repeat_run import ARMS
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
    from rtm_repair_memodaydory_repeat_run import (
        FROZEN,
        QUESTIONS,
        WEIGHTS,
        expected,
        schedule,
    )

    path = folder / "repeat.json"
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
    from rtm_repair_memodaydory_repeat_prepare import TEST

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
