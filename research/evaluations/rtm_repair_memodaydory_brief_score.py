"""Post-seal scoring, independent verification and replay for 32 paired numerical paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_brief_check import check

DIRECT = (1, 2, 5, 6, 7, 12, 13, 14, 15, 18, 19, 20, 25, 26, 27, 28, 29, 30, 31)
CANDIDATE = 21


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def diagnostics(raw):
    """Independently check normalization geometry, delayed edits and direct readout."""
    for key, shape in (
        ("scores", (32, 8, 4, 2)),
        ("vectors", (18, 8, 8, 3072)),
        ("diag", (18, 8, 8, 6)),
        ("h42", (16, 8, 8, 3072)),
    ):
        x = raw[key]
        if x.shape != shape or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid FP32 capture {key}")
    for key, shape in (
        ("lengths", (2, 8, 8)),
        ("isolatedLengths", (2, 8, 8)),
        ("position", (8, 8)),
        ("spans", (8, 8, 2, 2)),
        ("ns", (32, 8)),
        ("peak", (32, 8)),
        ("baseline", (32, 8)),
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
    shared = raw["shared"]
    if (
        shared.shape != (8, 4)
        or shared.dtype != np.bool_
        or shared.sum() != 8
        or (shared & ~numeric).any()
    ):
        raise ValueError("Invalid shared quantity assignment")
    formula = raw["formulaLengths"]
    rows = numeric.repeat(2, axis=1)
    if (
        formula.shape != (8, 8)
        or formula.dtype != np.int64
        or (formula[rows] <= single[1, rows]).any()
        or not np.array_equal(formula[~rows], single[1, ~rows])
    ):
        raise ValueError("Unexpected formula lengths")
    brief = raw["briefLengths"]
    if (
        brief.shape != (8, 8)
        or brief.dtype != np.int64
        or (brief <= 0).any()
        or (brief[rows] >= formula[rows]).any()
        or not np.array_equal(brief[~rows], formula[~rows])
    ):
        raise ValueError("Unexpected short question lengths")
    s = raw["scores"].astype(float)
    for i, src in enumerate((2, 7, 15, 20), 28):
        # Inputs are finite FP32. Add the stored FP32 constant and round to FP32.
        intended = np.add(raw["scores"][src], np.float32(0.8), dtype=np.float32)
        if not np.array_equal(raw["scores"][i], intended):
            raise ValueError("Incorrect constant shift")
    checks = []
    for g in (0, 1):
        # Vectors for 4,5,6,8,...,13 in each block. Arm 4 has the same unedited
        # state as arm 8, but its fixed gate is unsigned even on a shared pair.
        saved = h[8 * g : 8 * (g + 1)]
        h42 = saved[[2, 0, 1, 2, 3, 4, 5, 6, 7]]
        audit = diag[9 * g : 9 * (g + 1)]
        applied = vec[9 * g : 9 * (g + 1)]
        for i in range(9):
            base = 0 if i in (0, 3, 4, 6) else 1
            _close(h42[i], h42[base])
            _close(audit[i, :, :, 0], audit[base, :, :, 0])
        x, y = h42[:, :, ::2], h42[:, :, 1::2]
        diff = (x - y) / 2
        length = np.linalg.norm(diff, axis=-1)
        cap = 0.05 * np.minimum(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1))
        gap = abs(audit[:, :, ::2, 0] - audit[:, :, 1::2, 0])
        gate = gap / (gap + np.log(3.0))
        gate[3:, shared] = -1
        delta = (
            diff
            * np.minimum(1, cap / np.maximum(length, 1e-30))[..., None]
            * gate[..., None]
        )
        expected = np.stack([delta, -delta], axis=3).reshape(h42.shape)
        _close(applied, expected)
        used = np.minimum(length, cap) * abs(gate)
        for i, value in enumerate(
            (gate, cap, length, used, used / np.maximum(cap, 1e-30)), 1
        ):
            _close(audit[:, :, :, i], value.repeat(2, axis=2))
        if (audit[..., 2:] < 0).any() or (audit[..., 5] > 1.00001).any():
            raise ValueError("Invalid gate or write")
        offset = g * 13
        # Local indices 0..12 correspond to arms 2..14 or 15..27.
        block = s[offset + 2 : offset + 15]
        values = raw["scores"][offset + 2 : offset + 15]
        bound = block[[3, 10]] + (block[5] - block[0])
        error = abs(block[[4, 11]] - bound)
        rounding = 0.5 * (
            abs(np.spacing(values[5])).astype(float)
            + abs(np.spacing(values[[4, 11]])).astype(float)
        )
        if np.any(error > rounding + 1e-6 + 1e-5 * abs(bound)):
            raise AssertionError("Inconsistent bounded X increments")
        mean = np.where(shared[..., None], block[4].mean(-1, keepdims=True), block[4])
        _close(block[12], mean)
        unchanged = []
        for dest, base in ((6, 2), (10, 3), (11, 4), (12, 4)):
            a, b = block[dest, ~shared], block[base, ~shared]
            _close(a, b)
            unchanged.append(float(abs(a - b).max()))
        checks.append(
            {
                "maxDirectionError": float(abs(applied - expected).max()),
                "maxBoundError": float(error.max()),
                "boundChangesAtZero": int(((block[[4, 11]] > 0) != (bound > 0)).sum()),
                "maxMeanError": float(abs(block[12] - mean).max()),
                "cappedShared": (length[3:, shared] > cap[3:, shared]).sum(1).tolist(),
                "maxOtherShift": max(unchanged),
            }
        )
    changed = (s[2:15] > 0) != (s[15:28] > 0)
    return {
        "fullTokens": lengths.sum((1, 2)).tolist(),
        "singleTokens": single.sum((1, 2)).tolist(),
        "formulaTokens": int(formula.sum()),
        "briefTokens": int(brief.sum()),
        "blocks": checks,
        "changedNonNumeric": changed[:, ~numeric].sum((1, 2)).tolist(),
        "maxOtherPromptShift": float(abs(s[2:15, ~numeric] - s[15:28, ~numeric]).max()),
        "changedFromCandidate": ((s > 0) != (s[CANDIDATE] > 0)).sum((1, 2, 3)).tolist(),
    }


def partitions(raw, yes):
    good = (raw["scores"] > 0) == yes
    numeric = raw["numeric"]
    shared = raw["shared"]
    groups = (shared, numeric & ~shared, ~numeric)

    def parts(x):
        return np.stack([x[:, m].sum((1, 2)) for m in groups], axis=1).tolist()

    return {
        "groups": ["shared", "distinct", "other"],
        "hits": parts(good),
        "fixedByBrief": parts(~good[2:15] & good[15:28]),
        "lostByBrief": parts(good[2:15] & ~good[15:28]),
        "fixedByCandidate": parts(~good & good[CANDIDATE]),
        "lostByCandidate": parts(good & ~good[CANDIDATE]),
        "splitAnswers": np.stack(
            [
                (
                    (raw["scores"][:, m][:, :, 0] > 0)
                    != (raw["scores"][:, m][:, :, 1] > 0)
                ).sum(1)
                for m in groups
            ],
            axis=1,
        ).tolist(),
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
        "betterThanPrior": hits[c] > max(hits[i] for i in (3, 4, 9, 10, 11)),
        "source": hits[c] > max(hits[j] for j in (16, 17, 22, 23, 24)),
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


def rank_and_bias(raw, yes):
    """Pair ranking and post-hoc feasibility, without applying any fitted offset."""
    s = raw["scores"].astype(float)
    split = yes[..., 0] != yes[..., 1]
    ranks = {}
    for name, mask in (("numeric", raw["numeric"]), ("other", ~raw["numeric"])):
        pick = split & mask
        gap = (s[:, pick, 0] - s[:, pick, 1]) * np.where(yes[pick, 0], 1, -1)
        ranks[name] = np.stack(
            [(gap > 0).sum(1), (gap == 0).sum(1), (gap < 0).sum(1)], 1
        ).tolist()
    goal = s[CANDIDATE] > 0
    cuts = {}
    for i in (2, 7, 15, 20):
        lo = float(-s[i, goal].min()) if goal.any() else None
        hi = float(-s[i, ~goal].max()) if not goal.all() else None
        possible = lo is None or hi is None or lo < hi
        # Independent check for an ordering violation, including ties.
        if possible == bool((s[i, goal][:, None] <= s[i, ~goal][None, :]).any()):
            raise ArithmeticError("Inconsistent margin ordering")
        cuts[str(i)] = {"lowerOpen": lo, "upperClosed": hi, "possible": possible}
    return {
        "columns": ["positiveHigher", "tie", "positiveLower"],
        "pairedOrder": ranks,
        "uniformShiftToCandidate": cuts,
    }


def detail(raw, yes, layout, primary, sentinel):
    from rtm_repair_memodaydory_breakdown import summarize
    from rtm_repair_memodaydory_brief_run import ARMS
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
        "rankAndBias": rank_and_bias(raw, yes),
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
    from rtm_repair_memodaydory_brief_run import (
        FROZEN,
        QUESTIONS,
        WEIGHTS,
        expected,
        schedule,
    )

    path = folder / "brief.json"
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
    from rtm_repair_memodaydory_brief_prepare import TEST
    from rtm_repair_memodaydory_mistake_prepare import design, targets

    layout = design(TEST)[1]
    if not np.array_equal(raw["numeric"], layout // 2 % 2 == 0):
        raise ValueError("Unexpected assignment of numeric questions")
    # Reconstruct equality directly from the displayed units, before using labels.
    import re

    with np.load(folder / "questions.npz", allow_pickle=False) as reader:
        rows = reader["text"].tolist()
    equality = []
    for q, a, b in rows:
        values = [re.findall(r"([0-9]+) (ms|min|cm|s)(?![a-zA-Z])", s) for s in (a, b)]
        if any(len(v) != 1 for v in values) or values[0][0][1] != values[1][0][1]:
            raise ValueError("Invalid report units")
        equality.append(any(c.isdigit() for c in q) and values[0] == values[1])
    if not np.array_equal(np.reshape(equality, (8, 4)), raw["shared"]):
        raise ValueError("Shared quantities differ from prompts")
    yes, conflict, english = targets(TEST)
    if np.any(raw["shared"] & conflict):
        raise ValueError("Shared numerical fact should be invariant")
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
