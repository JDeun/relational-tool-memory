"""Post-seal diagnostics for the bridge trial, without a backbone forward."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_recall_fit import features
from rtm_repair_memodaydory_recall_restore import restore

READOUT = "779114ea64f7b8f6cca738f764b5308c35bae3718044fa78877c69b1af4c3c82"
QUESTIONS = "5c7885419d44e7f11c2f900e34d8b90154a729ce29482395ddaf3a11acfbe13a"
DIRECT = (0, 3, 4, 5, 7, 8, 10, 11)
FAMILIES = ("api", "mcp", "library", "framework")
FLAGS = ("shared", "near", "boundary", "numeric", "signal")
C = 2


def _check(a, shape, dtype):
    if (
        type(a) is not np.ndarray
        or a.dtype != dtype
        or a.shape != shape
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"Expected finite {dtype} array of shape {shape}")


def _heads(h, relation, theta):
    """Independent FP64 diagnostic scores. Actual routes use the saved FP32 reads."""
    pair = features(h.reshape(32, 2, -1))
    x = h.astype(np.float64)
    unit = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    return (pair @ relation).reshape(8, 4), (unit @ theta[:-1] + theta[-1]).reshape(
        8, 4, 2
    )


def _cycle(h, delta, relation, theta):
    """Audit both heads after withdrawal, residual correction and reapplication.

    This tests state and frozen readout reproducibility, not the downstream
    backbone or a refit. The packed residual audit runs independently in restore.
    """
    audit = restore(h, delta)
    changed = (delta != 0).any(axis=-1)
    post = h.copy()
    post[changed] += delta[changed]
    written = (post.view(np.uint32) != h.view(np.uint32)).any(-1).reshape(8, 4, 2)
    removed = post.copy()
    removed[changed] -= delta[changed]
    residual = removed.view(np.uint32) != h.view(np.uint32)
    corrected = removed.copy()
    corrected[residual] = h[residual]
    reapplied = corrected.copy()
    reapplied[changed] += delta[changed]
    pre, edited, naive, clean, again = (
        _heads(x, relation, theta) for x in (h, post, removed, corrected, reapplied)
    )
    heads = {}
    for j, name in enumerate(("relation", "orientation")):
        if (
            pre[j].tobytes() != clean[j].tobytes()
            or edited[j].tobytes() != again[j].tobytes()
        ):
            raise ArithmeticError("Frozen readout failed to restore")
        heads[name] = {
            "naiveMaxAbsDrift": float(np.max(abs(naive[j] - pre[j]))),
            "naiveSignChanges": int(((naive[j] > 0) != (pre[j] > 0)).sum()),
            "naiveCutChanges": int(
                ((abs(naive[j]) >= 0.25) != (abs(pre[j]) >= 0.25)).sum()
            ),
            "correctedExact": True,
            "reappliedExact": True,
        }
    return (
        {
            **audit,
            "headsFP64": heads,
            "appliedWithdrawalErrors": int(residual.sum()),
        },
        pre,
        edited,
        written,
    )


def _changes(correct, control):
    ours, other = correct[C], correct[control]
    return {
        "arm": int(control),
        "fixed": np.flatnonzero(ours & ~other).tolist(),
        "lost": np.flatnonzero(~ours & other).tolist(),
        "net": int(ours.sum()) - int(other.sum()),
    }


def detail(raw, yes, layout, relation, theta):
    """Summarize 32 paired observations. Timing repeats never add observations."""
    _check(yes, (8, 4, 2), bool)
    _check(layout, (8, 4), np.int64)
    if sorted(layout.ravel()) != list(range(32)):
        raise ValueError("Invalid situation assignment")
    for k in FLAGS:
        _check(raw[k], (8, 4), bool)
    for k in ("bits", "strong", "sent"):
        _check(raw[k], (12, 8, 8), bool)
    for k in ("orientation", "tail", "final"):
        _check(raw[k], (12, 8, 8), np.float32)
    for k in ("raw", "gate"):
        _check(raw[k], (12, 8, 4), np.float32)
    _check(raw["ns"], (3, 12, 8), np.int64)
    if (raw["ns"] <= 0).any():
        raise ValueError("Nonpositive execution time")
    width = len(theta) - 1
    _check(theta, (width + 1,), np.float32)
    _check(relation, (2 * width + 2,), np.float32)
    for k in ("h42", "delta"):
        _check(raw[k], (12, 8, 8, width), np.float32)
    h = raw["h42"][C].reshape(64, width)
    delta = raw["delta"][C].reshape(64, width)
    if not np.all(raw["h42"].view(np.uint32) == raw["h42"][C].view(np.uint32)):
        raise ValueError("Pre-write states differ")
    states, pre, post, written = _cycle(h, delta, relation, theta)
    bits = raw["bits"].reshape(12, 8, 4, 2)
    good = bits == yes
    hits = good.sum((1, 2, 3)).tolist()
    total = [sum(map(int, arm.flat)) for arm in raw["ns"].transpose(1, 0, 2)]
    best = min(DIRECT, key=lambda i: (-hits[i], total[i], i))
    scenario = layout // 4
    family = scenario // 2
    conflict = yes[..., 0] ^ yes[..., 1]
    english = layout % 2 == 0
    r, g = raw["raw"][C], raw["gate"][C]
    o, strong, sent = (
        raw[k][C].reshape(8, 4, 2) for k in ("orientation", "strong", "sent")
    )
    for recorded, calculated in zip((r, o), pre, strict=True):
        if not np.allclose(recorded, calculated, rtol=2e-6, atol=2e-5):
            raise ValueError("Frozen readout does not explain saved evidence")
    use = g != 0
    eligible = use & ~strong.any(-1)
    pending = ~(strong | sent)
    expected = np.where(abs(r) >= 0.25, np.clip(r, -1, 1), 0)
    if (
        not np.array_equal(expected, g)
        or not np.array_equal(strong, abs(o) >= 0.25)
        or not np.array_equal(sent, ~strong & strong[..., ::-1] & use[..., None])
        or (written & ~eligible[..., None]).any()
    ):
        raise ValueError("Inconsistent route")
    predicted = np.where(strong, o > 0, raw["final"][C].reshape(8, 4, 2) > 0)
    predicted[sent] = ((o[..., ::-1] > 0) ^ (g[..., None] > 0))[sent]
    if not np.array_equal(predicted, bits[C]):
        raise ValueError("Inconsistent candidate bits")
    right = good[C]
    forced = (r > 0) == conflict
    orientation = (o > 0) == yes
    active = written.any(-1)
    # A polarity tie suppresses the proposed edit even with a decisive gate.
    sign = np.where(g < 0, np.float32(1), np.float32(-1))
    vote = np.where(eligible, np.sign(o[..., 0] + sign * o[..., 1]), 0)
    polarity = np.stack((vote, vote * sign), axis=-1).astype(np.int8)
    voted = polarity != 0
    if (written & ~voted).any():
        raise ValueError("Written row without a directional vote")

    def cell(mask):
        right_all = good[:, mask]
        both = right_all.all(-1)
        return {
            "pairs": int(mask.sum()),
            "active": int(use[mask].sum()),
            "abstain": int((~use[mask]).sum()),
            "relationCorrect": int((use & forced)[mask].sum()),
            "relationWrong": int((use & ~forced)[mask].sum()),
            "relationForced": int(forced[mask].sum()),
            "orientationForced": int(orientation[mask].sum()),
            "orientationWeakCorrect": int((orientation & ~strong)[mask].sum()),
            "strong": int(strong[mask].sum()),
            "strongCorrect": int((strong & right)[mask].sum()),
            "sent": int(sent[mask].sum()),
            "sentCorrect": int((sent & right)[mask].sum()),
            "pending": int(pending[mask].sum()),
            "pendingCorrect": int((pending & right)[mask].sum()),
            "eligible": int(eligible[mask].sum()),
            "written": int(active[mask].sum()),
            "polarityRows": int(voted[mask].sum()),
            "polarityCorrect": int((voted & ((polarity > 0) == yes))[mask].sum()),
            "hits": right_all.sum((1, 2)).tolist(),
            "both": both.sum(1).tolist(),
            "fixed": (right_all[C] & ~right_all).sum((1, 2)).tolist(),
            "lost": (~right_all[C] & right_all).sum((1, 2)).tolist(),
            "fixedPairs": (both[C] & ~both).sum(1).tolist(),
            "lostPairs": (~both[C] & both).sum(1).tolist(),
        }

    groups = {
        "overall": np.ones_like(use),
        **{k: raw[k] for k in FLAGS},
        "otherNumeric": raw["numeric"]
        & ~(raw["shared"] | raw["near"] | raw["boundary"]),
        "category": ~raw["numeric"],
        "noSignal": ~raw["signal"],
        "signalSame": raw["signal"] & ~conflict,
        "conflict": conflict,
        "same": ~conflict,
        "en": english,
        "ko": ~english,
        "use": use,
        "abstain": ~use,
        "gateRight": use & forced,
        "gateWrong": use & ~forced,
        "bothWeak": ~strong.any(-1),
        "transfer": sent.any(-1),
        "eligible": eligible,
        "written": active,
        "unwritten": ~active,
        **{name: family == j for j, name in enumerate(FAMILIES)},
    }
    cells = {k: cell(m) for k, m in groups.items()}
    for name, mask in (("positive", yes), ("negative", ~yes)):
        cells[name] = {"rows": int(mask.sum()), "hits": good[:, mask].sum(1).tolist()}
    situations = [cell(scenario == j) for j in range(8)]
    pairs = []
    for b, p in np.ndindex(8, 4):
        row = np.s_[b, p]
        correct = good[:, b, p]
        cols = np.s_[:, b, 2 * p : 2 * p + 2]
        pairs.append(
            {
                "batch": b,
                "pair": p,
                "scenario": int(scenario[row]),
                "family": FAMILIES[family[row]],
                "english": bool(english[row]),
                "conflict": bool(conflict[row]),
                "yes": yes[row].tolist(),
                "flags": [k for k in FLAGS if raw[k][row]],
                "relation": float(r[row]),
                "gate": float(g[row]),
                "gateCorrect": bool(forced[row]) if use[row] else None,
                "orientation": o[row].tolist(),
                "strong": strong[row].tolist(),
                "sent": sent[row].tolist(),
                "eligible": bool(eligible[row]),
                "polarity": polarity[row].tolist(),
                "written": written[row].tolist(),
                "relationAfterFP64": float(post[0][row]),
                "orientationAfterFP64": post[1][row].tolist(),
                "bits": bits[:, b, p].tolist(),
                "tail": raw["tail"][cols].tolist(),
                "final": raw["final"][cols].tolist(),
                "vs3": _changes(correct, 3),
                "vsBest": _changes(correct, best),
            }
        )
    return {
        "hits": hits,
        "totalNs": total,
        "bestDirect": best,
        "cells": cells,
        "situations": situations,
        "pairs": pairs,
        "writtenPairs": np.argwhere(active).tolist(),
        "states": states,
    }


def report(folder, readout, seal=None):
    """Require a supplied seal or one from the preceding independent verification."""
    check = folder / "check.json"
    if check.exists():
        checked = json.loads(check.read_text()).get("seal")
        if not checked or (seal is not None and checked != seal):
            raise ValueError("Inconsistent verification seal")
        seal = checked
    if not seal or io.sha(readout) != READOUT:
        raise ValueError("Expected a seal and the original frozen readout")
    path = folder / "bridge.json"
    raw = io.load(path, seal)
    meta = json.loads(path.read_text())
    if (
        meta.get("questions") != QUESTIONS
        or meta.get("weight") != READOUT
        or meta.get("direct") != list(DIRECT)
    ):
        raise ValueError("Unexpected trial inputs or direct controls")
    with np.load(readout, allow_pickle=False) as f:
        relation, theta = f["relation"], f["orientation"]
    from rtm_repair_memodaydory_bridge_prepare import TEST, design, targets

    result = detail(raw, targets(TEST)[0], design(TEST)[1], relation, theta)
    scores = folder / "scores.json"
    if scores.exists():
        saved = json.loads(scores.read_text())
        if any(saved[k] != result[k] for k in ("hits", "bestDirect")):
            raise ValueError("Independent counts disagree with saved comparison")
    return {"seal": seal, "readout": READOUT, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("readout", type=Path)
    parser.add_argument(
        "--seal", help="SHA-256 of bridge.json (defaults to check.json seal)"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.folder, args.readout, args.seal),
            sort_keys=True,
            allow_nan=False,
        )
    )
