"""Post-seal decisions, paired outcomes and strict costs for the bridge study."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_bridge_check as bridge_check
from rtm_repair_memodaydory_recall_check import _array, _same

DIRECT = (0, 3, 4, 5, 7, 8, 10, 11)
CANDIDATE = 2
TIMING = ("ns", "peak", "baseline")


def _costs(raw):
    ns, peak, base = (_array(raw.get(key), (3, 12, 8), key, np.int64) for key in TIMING)
    if (ns <= 0).any() or (base < 0).any() or (peak < base).any():
        raise ValueError("Invalid duration or RSS")
    # Preserve exact integer comparisons even if a sum exceeds int64.
    return ns.astype(object).sum(-1), peak.max(-1), (peak - base).max(-1)


def evaluate(raw, yes, layout):
    """Apply the predeclared accuracy, leave-one-situation and cost gates."""
    _array(yes, (8, 4, 2), "yes", np.bool_)
    _array(layout, (8, 4), "layout", np.int64)
    if not np.array_equal(np.sort(layout.ravel()), np.arange(32)):
        raise ValueError("Invalid situation layout")
    bits = _array(raw.get("bits"), (12, 8, 8), "bits", np.bool_)
    correct = bits.reshape(12, 8, 4, 2) == yes
    hits = correct.sum((1, 2, 3))
    by = np.stack([correct[:, layout // 4 == j].sum((1, 2)) for j in range(8)], 1)
    total, peak, extra = _costs(raw)
    best = min(DIRECT, key=lambda k: (-hits[k], sum(total[:, k]), k))
    c = CANDIDATE
    left = hits[:, None] - by
    gates = {
        "accuracy": bool(hits[c] > np.delete(hits, c).max()),
        "robust": bool((left[c] > left[best]).all()),
    }
    for name, values in (("time", total), ("peak", peak), ("extra", extra)):
        gates[name] = bool((values[:, c, None] < values[:, DIRECT]).all())
    return {
        "hits": hits.tolist(),
        "bestDirect": best,
        "scenarioHits": by.tolist(),
        "leaveOneOut": (left[c] - left[best]).tolist(),
        "totalNs": total.tolist(),
        "peakBytes": peak.tolist(),
        "extraBytes": extra.tolist(),
        "seconds": (total.astype(np.float64) / 1e9).tolist(),
        "perCorrect": [
            [t / 1e9 / int(h) if h else None for t, h in zip(times, hits, strict=True)]
            for times in total
        ],
        "medianSeconds": (np.median(raw["ns"], axis=-1) / 1e9).tolist(),
        "p95Seconds": (np.quantile(raw["ns"], 0.95, axis=-1) / 1e9).tolist(),
        "peakMiB": (peak / 2**20).tolist(),
        "extraMiB": (extra / 2**20).tolist(),
        **gates,
        "superior": all(gates.values()),
    }


def _rule(raw):
    probe = _array(raw.get("probe"), (8, 8), "probe").astype(np.float64)
    gap = np.abs(probe[:, ::2] - probe[:, 1::2])
    shared = raw["shared"]
    gate = raw["gate"][1]
    _same(gate, raw["raw"][1], "rule trace")
    ordinary = gap / (gap + np.log(3.0))
    if (
        (gate[shared] != -1).any()
        or (gate[~shared] < 0).any()
        or (gate[~shared] > 1).any()
        or not np.allclose(gate[~shared], ordinary[~shared], atol=1e-6, rtol=1e-5)
    ):
        raise ValueError("Incorrect rule gate")
    h = raw["h42"][0].astype(np.float64)
    left, right = h[:, ::2], h[:, 1::2]
    half = (left - right) / 2
    cap = 0.05 * np.minimum(
        np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1)
    )
    scale = np.minimum(1, cap / np.maximum(np.linalg.norm(half, axis=-1), 1e-30))
    expected = half * (gate * scale)[..., None]
    first, second = raw["delta"][1, :, ::2], raw["delta"][1, :, 1::2]
    if not np.array_equal(first, -second) or not np.allclose(
        first,
        expected,
        rtol=32 * np.finfo(np.float32).eps,
        atol=np.finfo(np.float32).smallest_subnormal,
    ):
        raise ValueError("Incorrect rule write")
    inactive = np.repeat(~first.any(-1), 2, axis=1)
    _same(raw["final"][1][inactive], raw["final"][0][inactive], "inactive rule")
    return {
        "maxRuleGateError": float(np.abs(gate - np.where(shared, -1, ordinary)).max()),
        "maxRuleDeltaError": float(np.abs(first - expected).max()),
    }


def _category(raw):
    for key in ("raw", "gate", "strong", "sent", "orientation", "delta"):
        if raw[key][10:].any():
            raise ValueError(f"Unexpected category control {key}")
    base = raw["tail"][0].reshape(8, 4, 2)
    enabled = raw["signal"] & ~raw["numeric"]
    shifted = np.where(enabled[..., None], base + np.float32(0.4), base)
    grouped = raw["shared"] | raw["near"]
    mean = shifted.mean(-1, dtype=np.float32, keepdims=True)
    averaged = np.where(grouped[..., None], mean, shifted)
    for i, expected in ((10, shifted), (11, averaged)):
        _same(raw["h42"][i], raw["h42"][0], f"category pre-write {i}")
        _same(raw["tail"][i], raw["tail"][0], f"category tail {i}")
        _same(raw["final"][i], expected.reshape(8, 8), f"category final {i}")
        if not np.array_equal(raw["bits"][i], raw["final"][i] > 0):
            raise ValueError(f"Incorrect category decisions {i}")
    return {"categoryOffsets": int(enabled.sum()), "averagedPairs": int(grouped.sum())}


def check(raw, relation, theta, order):
    """Validate captures before joining any answer labels."""
    _costs(raw)
    _array(order, (3, 8, 12), "expected order", np.int64)
    measured = _array(raw.get("order"), order.shape, "order", np.int64)
    if (
        not np.array_equal(measured, order)
        or (np.sort(measured) != np.arange(12)).any()
    ):
        raise ValueError("Incorrect schedule")
    _array(raw.get("phase"), (3, 8, 7, 4), "phase", np.int64)
    for name, shape in (
        ("lengths", (2, 8, 8)),
        ("isolatedLengths", (2, 8, 8)),
        ("briefLengths", (8, 8)),
        ("position", (8, 8)),
        ("spans", (8, 8, 2, 2)),
    ):
        if (_array(raw.get(name), shape, name, np.int64) <= 0).any():
            raise ValueError(f"Nonpositive {name}")
    for name in ("signal", "shared", "near", "boundary", "numeric"):
        _array(raw.get(name), (8, 4), name, np.bool_)
    signal, numeric = raw["signal"], raw["numeric"]
    near, boundary = raw["near"], raw["boundary"]
    if (
        not np.array_equal(raw["shared"], numeric & ~signal)
        or (near & boundary).any()
        or ((near | boundary) & ~(numeric & signal)).any()
    ):
        raise ValueError("Inconsistent relation masks")
    h = raw.get("h42")
    if type(h) is not np.ndarray or h.ndim != 4:
        raise ValueError("Invalid h42")
    captures = {}
    for name in (
        "bits",
        "strong",
        "sent",
        "orientation",
        "tail",
        "final",
        "raw",
        "gate",
        "h42",
        "delta",
    ):
        dtype = np.bool_ if name in ("bits", "strong", "sent") else np.float32
        columns = 4 if name in ("raw", "gate") else 8
        extra = (h.shape[-1],) if name in ("h42", "delta") else ()
        value = _array(raw.get(name), (12, 8, columns, *extra), name, dtype)
        captures[name] = value[:10]
    audit = bridge_check.verify(captures, relation, theta)
    return {**audit, **_rule(raw), **_category(raw)}


def detail(raw, yes, conflict, english, layout):
    from rtm_repair_memodaydory_overlap import compare
    from rtm_repair_memodaydory_swap import evaluate as paired

    bits = raw["bits"].reshape(12, 8, 4, 2)
    correct = bits == yes
    c = CANDIDATE
    r, g = raw["raw"][c], raw["gate"][c]
    use = g != 0
    bands = {
        "overall": np.ones_like(use),
        "shared": raw["shared"],
        "near": raw["near"],
        "boundary": raw["boundary"],
        "numeric": raw["numeric"],
        "category": ~raw["numeric"],
        "otherNumeric": raw["numeric"]
        & ~(raw["shared"] | raw["near"] | raw["boundary"]),
        "signal": raw["signal"],
        "noSignal": ~raw["signal"],
        "conflict": conflict,
        "same": ~conflict,
        "en": english,
        "ko": ~english,
        "use": use,
        "abstain": ~use,
    }
    cells = {}
    for name, mask in bands.items():
        good = correct[:, mask]
        cells[name] = {
            "pairs": int(mask.sum()),
            "active": int((mask & use).sum()),
            "relationCorrect": int((mask & use & ((g > 0) == conflict)).sum()),
            "relationForced": int((mask & ((r > 0) == conflict)).sum()),
            "both": good.all(-1).sum(1).tolist(),
            "hits": good.sum((1, 2)).tolist(),
            "fixed": (good[c] & ~good).sum((1, 2)).tolist(),
            "lost": (~good[c] & good).sum((1, 2)).tolist(),
        }
    for name, mask in (("positive", yes), ("negative", ~yes)):
        cells[name] = {
            "rows": int(mask.sum()),
            "hits": correct[:, mask].sum(1).tolist(),
        }
    # The paired routines read signs only, except for the true base margin
    # used to stratify strong/weak cases. Early exits have no final margin.
    scores = raw["final"].reshape(bits.shape).copy()
    early = (raw["strong"] | raw["sent"]).reshape(bits.shape)
    scores[early] = np.where(bits[early], 1, -1)
    pairs = paired(scores, yes, layout)
    relative = compare(scores, yes, layout, c)
    if not pairs["hits"] == relative["hits"] == cells["overall"]["hits"]:
        raise ArithmeticError("Unmatched paired results")
    return {"cells": cells, "paired": pairs, "relative": relative}


def report(stage, folder, readout, seal):
    import rtm_regex_alert as io
    import rtm_repair_memodaydory_bridge_run as run
    import rtm_repair_memodaydory_recall_score as prev_score

    path = folder / "bridge.json"
    questions = folder / "questions.npz"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    if (
        any(info.get(k) != v for k, v in run.expected().items())
        or not info.get("torch")
        or tuple(run.DIRECT) != DIRECT
        or run.REPEATS != 3
        or run.SEED != 981202
        or tuple(run.TIMING) != TIMING
        or any(raw[k].shape[2:] != shape for k, shape in run.CAPTURES.items())
        or io.sha(readout) != run.WEIGHT
        or io.sha(questions) != run.QUESTIONS
    ):
        raise ValueError("Protocol mismatch")
    with np.load(readout, allow_pickle=False) as f:
        audit = check(raw, f["relation"], f["orientation"], run.schedule())
    from rtm_repair_memodaydory_bridge_prepare import TEST, design, targets

    layout = design(TEST)[1]
    with np.load(questions, allow_pickle=False) as f:
        widths = prev_score.observations(raw, f["text"].tolist(), layout)
    yes, conflict, english = targets(TEST)
    if (raw["near"] & conflict).any() or (raw["boundary"] & ~conflict).any():
        raise ValueError("Invalid agreement panel")
    primary = evaluate(raw, yes, layout)
    if stage == "score":
        return primary
    if primary != json.loads((folder / "scores.json").read_text()):
        raise ValueError("Saved primary comparison mismatch")
    checks = {"seal": seal, "reproduced": True, "trace": audit, **widths}
    if stage == "verify":
        return checks
    if stage != "detail" or checks != json.loads((folder / "check.json").read_text()):
        raise ValueError("Verify saved bridge results before detail")
    return {"seal": seal, **detail(raw, yes, conflict, english, layout)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["score", "verify", "detail"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("readout", type=Path)
    parser.add_argument("seal")
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.stage, args.folder, args.readout, args.seal),
            sort_keys=True,
            allow_nan=False,
        )
    )
