"""Post-seal readout for the strict layer-42 relation memory trial."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_digit_score import observed
from rtm_repair_memodaydory_recall_check import check
from rtm_repair_memodaydory_recall_cost import verify

DIRECT = (0, 3, 4, 7, 8)
CANDIDATE = 2


def evaluate(raw, yes, layout):
    good = (raw["scores"] > 0) == yes
    hits = good.sum((1, 2, 3))
    ns = raw["ns"]
    total = ns.sum(-1)
    peak = raw["peak"].max(-1)
    extra = (raw["peak"] - raw["baseline"]).max(-1)
    c = CANDIDATE
    best = min(DIRECT, key=lambda k: (-hits[k], int(total[:, k].sum()), k))
    by = np.stack([good[:, layout // 4 == j].sum((1, 2)) for j in range(8)], 1)
    left = hits[:, None] - by
    gates = {
        "accuracy": bool(hits[c] > np.delete(hits, c).max()),
        "robust": bool((left[c] > left[best]).all()),
    }
    for name, matrix in (("time", total), ("peak", peak), ("extra", extra)):
        gates[name] = bool((matrix[:, c, None] < matrix[:, DIRECT]).all())
    return {
        "hits": hits.tolist(),
        "bestDirect": int(best),
        "scenarioHits": by.tolist(),
        "leaveOneOut": (left[c] - left[best]).tolist(),
        "totalNs": total.tolist(),
        "peakBytes": peak.tolist(),
        "extraBytes": extra.tolist(),
        "seconds": (total / 1e9).tolist(),
        "perCorrect": [
            [
                int(t) / 1e9 / int(h) if h else None
                for t, h in zip(times, hits, strict=True)
            ]
            for times in total
        ],
        "medianSeconds": (np.median(ns, axis=-1) / 1e9).tolist(),
        "p95Seconds": (np.quantile(ns, 0.95, axis=-1) / 1e9).tolist(),
        "peakMiB": (peak / 2**20).tolist(),
        "extraMiB": (extra / 2**20).tolist(),
        **gates,
        "superior": all(gates.values()),
    }


def observations(raw, rows, layout):
    if len(rows) != 32 or not np.array_equal(layout // 2 % 2 == 0, raw["numeric"]):
        raise ValueError("Invalid numeric observations")
    for key, flags in zip(("shared", "near", "boundary"), observed(rows), strict=True):
        if flags.sum() != 4 or not np.array_equal(flags.reshape(8, 4), raw[key]):
            raise ValueError("Unexpected " + key)
    pattern = r"[0-9]+ (?:ms|min|cm|s)(?![a-zA-Z])"
    signal = []
    for q, a, b in rows:
        if any(ch.isdigit() for ch in q):
            left, right = (re.findall(pattern, t) for t in (a, b))
            signal.append(left != right)
        else:
            signal.append(re.sub(pattern, "<>", a) != re.sub(pattern, "<>", b))
    if sum(signal) != 24 or not np.array_equal(
        np.reshape(signal, (8, 4)), raw["signal"]
    ):
        raise ValueError("Mismatched report signals")
    lengths = raw["briefLengths"]
    previous = raw["isolatedLengths"][1]
    changed = np.repeat(raw["numeric"], 2, axis=1)
    if (lengths > previous).any() or not np.array_equal(lengths < previous, changed):
        raise ValueError("Unexpected question rewrite")
    return {"tokens": int(lengths.sum()), "withPadding": int(lengths.max(1).sum() * 8)}


def detail(raw, yes, conflict, english, layout):
    from rtm_repair_memodaydory_overlap import compare
    from rtm_repair_memodaydory_sentinelscore import (
        CAPTURE,
        math,
        replay,
        source,
    )
    from rtm_repair_memodaydory_sentinelscore import (
        evaluate as cross,
    )
    from rtm_repair_memodaydory_swap import evaluate as paired

    s = raw["scores"]
    good = (s > 0) == yes
    r = raw["raw"][CANDIDATE]
    g = raw["gate"][CANDIDATE]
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
    for key, m in bands.items():
        score = good[:, m]
        cells[key] = {
            "pairs": int(m.sum()),
            "active": int((m & use).sum()),
            "relationCorrect": int((m & use & ((g > 0) == conflict)).sum()),
            "relationForced": int((m & ((r > 0) == conflict)).sum()),
            "both": score.all(-1).sum(1).tolist(),
            "hits": score.sum((1, 2)).tolist(),
            "fixed": (score[CANDIDATE] & ~score).sum((1, 2)).tolist(),
            "lost": (~score[CANDIDATE] & score).sum((1, 2)).tolist(),
        }
    for key, m in (("positive", yes), ("negative", ~yes)):
        cells[key] = {"rows": int(m.sum()), "hits": good[:, m].sum(1).tolist()}
    paired_result = paired(s, yes, layout)
    relative = compare(s, yes, layout, CANDIDATE)
    if not cells["overall"]["hits"] == paired_result["hits"] == relative["hits"]:
        raise ArithmeticError("Pair counts do not match")
    bank = source.load(io.ROOT / "rtm-dory2-sentinel-ce0b7ded4", CAPTURE)
    joined = cross(bank, s, yes)
    by_type = np.stack(
        [good[:, m].sum((1, 2)) for m in (conflict, ~conflict)], 1
    ).tolist()
    restored = replay.verify(bank)
    crossing = math.verify(bank, by_type, joined)
    if not restored["restored"] or not crossing["restored"]:
        raise ArithmeticError("Replay failed")
    return {
        "cells": cells,
        "paired": paired_result,
        "relative": relative,
        "capture": CAPTURE,
        "replay": restored,
        "crossing": crossing,
    }


def report(stage, folder, seal):
    from rtm_repair_memodaydory_recall_run import DIRECT as controls
    from rtm_repair_memodaydory_recall_run import QUESTIONS, WEIGHT, expected, schedule

    path = folder / "recall.json"
    raw = io.load(path, seal)
    info = json.loads(path.read_text())
    weight = folder.parent / "rtm-dory2-recall-0aded71f4" / "weight.npz"
    questions = folder / "questions.npz"
    if (
        any(info.get(k) != v for k, v in expected().items())
        or not info.get("torch")
        or tuple(controls) != DIRECT
        or io.sha(weight) != WEIGHT
        or io.sha(questions) != QUESTIONS
    ):
        raise ValueError("Protocol mismatch")
    with np.load(weight, allow_pickle=False) as f:
        audit = check(raw, f["weight"], schedule())
    from rtm_repair_memodaydory_recall_prepare import (
        TEST,
        design,
        targets,
        verify_retired_digit,
    )

    verify_retired_digit()
    layout = design(TEST)[1]
    with np.load(questions, allow_pickle=False) as f:
        widths = observations(raw, f["text"].tolist(), layout)
    yes, conflict, english = targets(TEST)
    if (raw["near"] & conflict).any() or (raw["boundary"] & ~conflict).any():
        raise ValueError("Invalid agreement panel")
    primary = evaluate(raw, yes, layout)
    if stage == "score":
        return primary
    saved = json.loads((folder / "scores.json").read_text())
    if primary != saved or not verify(raw, yes, layout, saved):
        raise ValueError("Unverified answer and resource comparison")
    checks = {"seal": seal, "reproduced": True, "trace": audit, **widths}
    if stage == "verify":
        return checks
    if stage != "detail" or checks != json.loads((folder / "check.json").read_text()):
        raise ValueError("Require independent trace verification first")
    return {"seal": seal, **detail(raw, yes, conflict, english, layout)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["score", "verify", "detail"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("seal")
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.stage, args.folder, args.seal), sort_keys=True, allow_nan=False
        )
    )
