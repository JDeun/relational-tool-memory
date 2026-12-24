"""Supplement the sealed CPU comparison without changing its primary gates.

The paired sign-flip diagnostic is exploratory. Both implementations process
the same eight batches. Exchanging their times within a batch requires a
symmetry assumption under the null. Shared machine load, order effects or
carryover may violate it. Enumerating all flips removes Monte Carlo error but
does not turn these batches into independent requests or new language samples.
Holm adjustment covers the four timing comparisons in this report only.
"""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_compactcheck as compactcheck
import rtm_repair_memodaydory_compactscore as compactscore
import rtm_repair_memodaydory_paircheck as paircheck
import rtm_repair_memodaydory_pairscore as pairscore


def sign_flip(differences):
    """Two-sided inclusive tail, using integer ns even when the total is large."""
    values = np.asarray(differences)
    if values.shape != (8,) or values.dtype.kind != "i":
        raise ValueError("Expected eight signed batch differences in nanoseconds")
    deltas = list(map(int, values))
    observed = abs(sum(deltas))
    extreme = 0
    for signs in product((-1, 1), repeat=8):
        total = sum(s * d for s, d in zip(signs, deltas, strict=True))
        extreme += abs(total) >= observed
    return extreme / 256


def holm(p):
    """Monotone Holm adjusted probabilities in the original arm order."""
    values = np.asarray(p)
    if (
        values.shape != (4,)
        or values.dtype.kind not in "iuf"
        or not ((values >= 0) & (values <= 1)).all()
    ):
        raise ValueError("Expected four finite probabilities")
    adjusted = [0.0] * 4
    bound = 0.0
    for rank, j in enumerate(np.argsort(values)):
        bound = max(bound, (4 - rank) * float(values[j]))
        adjusted[j] = min(1.0, bound)
    return adjusted


def timing_sensitivity(ns):
    """Describe chronological blocks and all one-batch deletions, keeping pairs intact."""
    values = np.asarray(ns)
    if values.dtype != np.int64 or values.shape != (2, 4, 8) or (values <= 0).any():
        raise ValueError("Need two positive time traces for each arm")

    def savings(ix):
        ref, trial = (v[:, ix].astype(np.float64).sum(-1) for v in values)
        return 100 * (1 - trial / ref)

    windows = [(0, 2), (2, 4), (4, 8)]
    slices = [savings(slice(a, b)) for a, b in windows]
    without = [savings(np.arange(8) != b) for b in range(8)]
    paired = 100 * (1 - values[1] / values[0])
    return {
        "blocks": [[a, b - 1] for a, b in windows],
        "timeSavedByBlockPct": np.stack(slices, axis=1).tolist(),
        "timeSavedWithoutBatchPct": np.stack(without, axis=1).tolist(),
        "medianPairedTimeSavedPct": np.median(paired, axis=-1).tolist(),
        "worstPairedTimeSavedPct": paired.min(-1).tolist(),
    }


def removal_cost(ns, hits):
    """Post-score sensitivity of seconds per correct answer to each whole batch."""
    ns, hits = map(np.asarray, (ns, hits))
    if (
        ns.shape != (2, 4, 8)
        or ns.shape != hits.shape
        or (hits < 0).any()
        or (hits > 8).any()
    ):
        raise ValueError("Expected eight aligned batches of eight inputs")
    if ns.dtype != np.int64 or hits.dtype.kind not in "iu" or (ns <= 0).any():
        raise ValueError("Invalid counters")
    totals = np.array([[sum(map(int, r)) for r in arm] for arm in ns], dtype=object)
    elapsed = totals[..., None] - ns
    retained = hits.sum(-1, keepdims=True) - hits
    per = np.full(ns.shape, None, dtype=object)
    valid = retained > 0
    per[valid] = elapsed[valid] / (retained[valid] * 1e9)
    return {"hitsByBatch": hits.tolist(), "perCorrectExcludingBatch": per.tolist()}


def metrics(raw, previous):
    """Score the two new implementations directly, even if their signs differ."""
    scores, ns = raw["scores"], raw["ns"]
    if (
        scores.shape != (2, 4, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or ns.shape != (2, 4, 8)
        or ns.dtype != np.int64
        or np.any(ns <= 0)
    ):
        raise ValueError("Invalid CPU predictions or elapsed times")
    constant, flip, layout = pairscore.design()
    reference = pairscore.evaluate(previous, constant, flip, layout)
    # Construct targets in the physical batch order. Invariant pairs retain
    # the same target under a swap of their two reports.
    context = layout // 4
    conflict = layout % 4 < 2
    truth = np.where(
        conflict[..., None],
        np.arange(2) == flip[context, 0, None],
        constant[context, None] == 0,
    )
    prior = (previous["scores"][:4] > 0) == truth
    right = (scores > 0) == truth

    def count(x):
        return x.sum(axis=(-3, -2, -1))

    def split(x):
        varying = count(x & conflict[..., None])
        return np.stack((varying, count(x) - varying), axis=-1)

    np.testing.assert_array_equal(count(prior), reference["hits"][:4])
    np.testing.assert_array_equal(split(prior), reference["byType"][:4])
    hits = count(right)
    gain = right[1] & ~right[0]
    loss = right[0] & ~right[1]
    np.testing.assert_array_equal(hits[1] - hits[0], count(gain) - count(loss))
    totals = [[sum(map(int, row)) for row in mode] for mode in ns]
    per_hit = [
        [t / (int(h) * 1e9) if h else None for t, h in zip(row, counts, strict=True)]
        for row, counts in zip(totals, hits, strict=True)
    ]
    delta = ns[0] - ns[1]
    p = [sign_flip(d) for d in delta]
    return {
        "hits": hits.tolist(),
        "accuracy": (hits / 64).tolist(),
        "byType": split(right).tolist(),
        "seconds": [[t / 1e9 for t in row] for row in totals],
        "perCorrect": per_hit,
        "postHocRemoval": removal_cost(ns, right.sum((-1, -2))),
        "corrected": count(gain).tolist(),
        "harmed": count(loss).tolist(),
        "correctedByType": split(gain).tolist(),
        "harmedByType": split(loss).tolist(),
        "priorHits": count(prior).tolist(),
        "correctedVsPrior": count(right & ~prior).tolist(),
        "harmedVsPrior": count(~right & prior).tolist(),
        "ratio": (ns[0] / ns[1]).tolist(),
        "wins": (delta > 0).sum(axis=1).tolist(),
        "ties": (delta == 0).sum(axis=1).tolist(),
        "p": p,
        "holm": holm(p),
    }


def _confirmed(folder):
    card = json.loads((folder / "scores.json").read_text())
    audit = json.loads((folder / "check.json").read_text())
    if audit.get("reproduced") is not True:
        raise ValueError("Primary reproduction not confirmed")
    return card, audit


def report(folder, digest, prior, prior_sha):
    card, audit = _confirmed(folder)
    old_card, old_audit = _confirmed(prior)
    if (
        card["sources"] != [digest, prior_sha]
        or card["arms"] != compactscore.EXPECTED["arms"]
    ):
        raise ValueError("Different compact score inputs or arm order")
    raw, previous = compactscore.archives(folder, digest, prior, prior_sha)
    if paircheck.check(previous, old_card) != old_audit:
        raise ValueError("Prior reproduction differs from saved audit")
    if compactcheck.check(raw, previous, card["metrics"]) != audit:
        raise ValueError("Compact reproduction differs from saved audit")
    np.testing.assert_array_equal(
        raw["counts"][:, 0].sum(axis=1), card["metrics"]["positions"]
    )
    result = metrics(raw, previous)
    np.testing.assert_array_equal(result["priorHits"], old_card["hits"][:4])
    np.testing.assert_array_equal(result["wins"], audit["timeWins"])
    return {
        "sources": [digest, prior_sha],
        "arms": card["arms"],
        "implementations": ["standard", "compact"],
        "exploratory": True,
        "layout": (
            "Hits, accuracy (fraction of 64), seconds and perCorrect (seconds per "
            "correct answer, null for zero hits) are implementation by arm. "
            "ByType appends conflict and invariant, each out of 32. Corrected "
            "and harmed compare compact to remeasured standard by arm. "
            "VsPrior compares each implementation with the prior paired run. "
            "Ratio is standard / compact wall time by arm and batch. Wins count "
            "strictly faster compact batches out of eight. Ties are separate. "
            "Post hoc removal reports hits per batch and seconds per correct excluding each batch, with null for zero hits."
        ),
        "diagnostic": (
            "Exploratory only. Per arm, p is the inclusive two-sided tail of "
            "the absolute sum of paired nanosecond differences over all 256 sign "
            "flips. Holm adjusts the four p-values. Within-batch exchangeability "
            "can fail under load drift or carryover. No new accuracy sample or "
            "change to the registered decision. Sensitivity uses chronological blocks (inclusive zero-based indices), "
            "one whole batch dropped at a time by arm, and median and minimum paired savings across the eight batches."
        ),
        "metrics": result,
        "loadSensitivity": timing_sensitivity(raw["ns"]),
    }


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("FOLDER SHA PRIOR PRIOR_SHA")
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]),
            sort_keys=True,
            allow_nan=False,
        )
    )
