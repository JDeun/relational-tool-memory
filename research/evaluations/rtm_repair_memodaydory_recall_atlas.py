"""Situation-level audit of fixed margins for ten relation-read paths."""

import numpy as np

CANDIDATE = 2
DIRECT = (0, 3, 4, 7, 8)


def _leave_one_out(good, scenarios):
    """Recount the 56 retained answers, with all accuracy ties preserved."""
    rows = []
    for omitted in range(8):
        keep = scenarios != omitted
        candidate = int(good[CANDIDATE][keep].sum())
        direct = [int(good[k][keep].sum()) for k in DIRECT]
        best = max(direct)
        rows.append(
            {
                "omitted": omitted,
                "candidateHits": candidate,
                "directHits": direct,
                "advantage": [candidate - hits for hits in direct],
                "bestDirect": [
                    k for k, hits in zip(DIRECT, direct, strict=True) if hits == best
                ],
                "bestHits": best,
                "vsBest": candidate - best,
            }
        )
    return rows


def summarize(scores, yes, layout):
    """Summarize a frozen comparison. The zero margin predicts false.

    Comparisons follow path index. Each count vector follows scenario ID.
    Pair gains and losses count transitions into and out of two correct
    endpoints. Omission results use the top-level direct path order.
    """
    for value, shape, dtype, name in (
        (scores, (10, 8, 4, 2), np.float32, "scores"),
        (yes, (8, 4, 2), np.bool_, "answers"),
        (layout, (8, 4), np.int64, "layout"),
    ):
        if (
            type(value) is not np.ndarray
            or value.shape != shape
            or value.dtype != dtype
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid {name}")
    if not np.array_equal(np.sort(layout, axis=None), np.arange(32)):
        raise ValueError("Expected a permutation of the 32 pair identifiers")

    scenarios = layout // 4
    good = (scores > 0) == yes
    both = good.all(axis=-1)
    candidate = good[CANDIDATE]

    def counts(mask):
        return [int(mask[scenarios == i].sum()) for i in range(8)]

    def cell(b, p, e):
        code = int(layout[b, p])
        return {
            "batch": b,
            "pair": p,
            "scenario": code // 4,
            "question": code // 2 % 2,
            "language": code % 2,
            "endpoint": e,
            "candidateMargin": float(scores[CANDIDATE, b, p, e]),
            "target": bool(yes[b, p, e]),
        }

    comparisons = []
    for k, previous in enumerate(good):
        changes = [
            {
                **cell(b, p, e),
                "previousMargin": float(scores[k, b, p, e]),
                "fixed": bool(candidate[b, p, e]),
            }
            for b, p, e in np.argwhere(candidate != previous).tolist()
        ]
        comparisons.append(
            {
                "path": k,
                "fixed": counts(candidate & ~previous),
                "lost": counts(~candidate & previous),
                "pairFixed": counts(both[CANDIDATE] & ~both[k]),
                "pairLost": counts(~both[CANDIDATE] & both[k]),
                "changes": changes,
            }
        )

    errors = []
    for b, p, e in np.argwhere(~candidate).tolist():
        correct = np.flatnonzero(good[:, b, p, e]).tolist()
        errors.append(
            {
                **cell(b, p, e),
                "correctPeers": correct,
                "correctDirect": [k for k in DIRECT if k in correct],
            }
        )
    return {
        "candidate": CANDIDATE,
        "direct": list(DIRECT),
        "hits": good.sum((1, 2, 3)).tolist(),
        "wholePairs": both.sum((1, 2)).tolist(),
        "comparisons": comparisons,
        "leaveOneOut": _leave_one_out(good, scenarios),
        "candidateErrors": errors,
        "uniqueCandidateErrors": sum(
            len(r["correctPeers"]) == len(scores) - 1 for r in errors
        ),
        "uniqueVsDirect": sum(len(r["correctDirect"]) == len(DIRECT) for r in errors),
    }
