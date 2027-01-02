"""Post-seal, paired accuracy and strict resource gates for the 19-path flow test."""

import numpy as np

DIRECT = (0, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16)
CANDIDATE = 11
FAMILIES = ("api", "mcp", "library", "framework")


def _array(value, shape, dtype, name):
    if type(value) is not np.ndarray or value.shape != shape or value.dtype != dtype:
        raise ValueError(f"Invalid {name}")
    return value


def _resources(raw, hits):
    ns, peak, baseline = (
        _array(raw.get(key), (3, 19, 8), np.int64, key)
        for key in ("ns", "peak", "baseline")
    )
    if (ns <= 0).any() or (baseline <= 0).any() or (peak < baseline).any():
        raise ValueError("Invalid timing or resident memory")
    # Compare unrounded integers. Each batch has its own worker and baseline.
    total = ns.astype(object).sum(axis=2)
    high = peak.max(axis=2)
    extra = (peak - baseline).max(axis=2)
    summary = {
        "totalNs": total.tolist(),
        "peakBytes": high.tolist(),
        "extraBytes": extra.tolist(),
        "seconds": (total.astype(float) / 1e9).tolist(),
        "perCorrect": [
            [
                t / 1e9 / h if h else None
                for t, h in zip(row, hits.tolist(), strict=True)
            ]
            for row in total
        ],
        "medianSeconds": (np.median(ns, axis=2) / 1e9).tolist(),
        "p95Seconds": (np.quantile(ns, 0.95, axis=2) / 1e9).tolist(),
        "peakMiB": (high / 2**20).tolist(),
        "extraMiB": (extra / 2**20).tolist(),
        "overallSeconds": [t / 1e9 for t in total.sum(axis=0)],
        "overallPerCorrect": [
            t / 1e9 / (3 * h) if h else None
            for t, h in zip(total.sum(axis=0), hits.tolist(), strict=True)
        ],
        "overallPeakBytes": high.max(axis=0).tolist(),
        "overallExtraBytes": extra.max(axis=0).tolist(),
    }
    passes = {
        name: (values[:, CANDIDATE, None] < values[:, DIRECT])
        for name, values in (("time", total), ("peak", high), ("extra", extra))
    }
    summary["passesByRepeatAndDirect"] = {k: v.tolist() for k, v in passes.items()}
    return summary, total.sum(axis=0), {k: bool(v.all()) for k, v in passes.items()}


def _cell(good, mask):
    selected = good[:, mask]
    both = selected.all(axis=2)
    return {
        "pairs": int(mask.sum()),
        "hits": selected.sum((1, 2)).tolist(),
        "both": both.sum(axis=1).tolist(),
        "fixed": (selected[CANDIDATE] & ~selected).sum((1, 2)).tolist(),
        "lost": (~selected[CANDIDATE] & selected).sum((1, 2)).tolist(),
        "fixedPairs": (both[CANDIDATE] & ~both).sum(axis=1).tolist(),
        "lostPairs": (~both[CANDIDATE] & both).sum(axis=1).tolist(),
    }


def _breakdown(raw, good, target, layout):
    scenario = layout // 4
    english = layout % 2 == 0
    conflict = target[..., 0] != target[..., 1]
    groups = {
        "overall": np.ones_like(conflict),
        "same": ~conflict,
        "conflict": conflict,
        "en": english,
        "ko": ~english,
        **{name: scenario // 2 == k for k, name in enumerate(FAMILIES)},
    }
    for key in ("signal", "numeric", "boundary", "near", "shared"):
        if key in raw:
            groups[key] = _array(raw[key], (8, 4), np.bool_, key)
    if "numeric" in groups:
        groups["category"] = ~groups["numeric"]
    if "signal" in groups:
        groups["noSignal"] = ~groups["signal"]
    # The stored gate retains the historical hard threshold. A nonzero
    # subthreshold relation can still produce an active write in arm 11.
    if "raw" in raw:
        relation = _array(raw["raw"], (19, 8, 4), np.float32, "raw")[CANDIDATE]
        if not np.isfinite(relation).all():
            raise ValueError("Invalid relation")
        groups["soft"] = (np.abs(relation) > 0) & (np.abs(relation) < 0.25)
    if "gate" in raw:
        g = _array(raw["gate"], (19, 8, 4), np.float32, "gate")[CANDIDATE]
        if not np.isfinite(g).all():
            raise ValueError("Invalid gate")
        groups["use"] = g != 0
        groups["abstain"] = g == 0
        groups["gateRight"] = (g != 0) & ((g > 0) == conflict)
        groups["gateWrong"] = (g != 0) & ((g > 0) != conflict)
    cells = {name: _cell(good, mask) for name, mask in groups.items()}
    for name, mask in (("positive", target), ("negative", ~target)):
        cells[name] = {"rows": int(mask.sum()), "hits": good[:, mask].sum(1).tolist()}
    return cells


def evaluate(raw, target):
    """Use one vote per endpoint. Timing repeats never add observations."""
    if not isinstance(raw, dict):
        raise TypeError("Expected a capture dictionary")
    y = _array(target, (8, 8), np.bool_, "target")
    bits, sent, strong = (
        _array(raw.get(name), (19, 8, 8), np.bool_, name)
        for name in ("bits", "sent", "strong")
    )
    if (sent & strong).any():
        raise ValueError("Overlapping direct and transferred exits")
    layout = _array(raw.get("layout"), (8, 4), np.int64, "layout")
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Invalid pair layout")
    scenario = layout // 4
    good = (bits == y).reshape(19, 8, 4, 2)
    hits = good.sum((1, 2, 3))
    pair_hits = good.sum(axis=-1)
    both = pair_hits == 2
    by = np.stack([pair_hits[:, scenario == j].sum(axis=1) for j in range(8)], 1)
    complete = np.stack([both[:, scenario == j].sum(axis=1) for j in range(8)], 1)
    costs, durations, gates = _resources(raw, hits)
    best = min(DIRECT, key=lambda j: (-int(hits[j]), durations[j], j))
    left = hits[:, None] - by
    # Re-select the most accurate direct control for each omitted scenario.
    gaps = left[CANDIDATE] - left[list(DIRECT)]
    gates["robust"] = bool((gaps > 0).all())
    gates["accuracy"] = bool(hits[CANDIDATE] > np.delete(hits, CANDIDATE).max())
    exits = {}
    for name, mask in (
        ("strong", strong),
        ("sent", sent),
        ("remaining", ~(strong | sent)),
    ):
        exits[name] = mask.sum((1, 2)).tolist()
        exits[name + "Correct"] = (mask & (bits == y)).sum((1, 2)).tolist()
    # Activity and margin changes describe the mechanism, never an extra gate.
    changes = {
        "changedBits": bits[CANDIDATE] != bits[0],
    }
    for name in ("amplitude", "final"):
        if name in raw:
            data = _array(raw[name], (19, 8, 8), np.float32, name)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite {name}")
            if name == "amplitude":
                changes["activeWrites"] = data[CANDIDATE] != 0
            else:
                changes["changedMargins"] = (data[CANDIDATE] != data[0]) & ~(
                    strong[CANDIDATE] | sent[CANDIDATE]
                )
    return {
        "candidateByScenario": {
            key: [int(mask.reshape(8, 4, 2)[scenario == j].sum()) for j in range(8)]
            for key, mask in changes.items()
        },
        "direct": list(DIRECT),
        "hits": hits.tolist(),
        "both": both.sum((1, 2)).tolist(),
        "bestDirect": best,
        "scenarioHits": by.tolist(),
        "scenarioBoth": complete.tolist(),
        "pairHits": pair_hits.tolist(),
        "pairLayout": layout.tolist(),
        "leaveOneOut": gaps.min(axis=0).tolist(),
        "leaveOneOutByDirect": gaps.tolist(),
        "cells": _breakdown(raw, good, y.reshape(8, 4, 2), layout),
        **exits,
        **costs,
        **gates,
        "superior": all(gates.values()),
    }
