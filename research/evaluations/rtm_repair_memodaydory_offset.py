"""Cost in old decisions of matching new RTM decisions or their accuracy."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "21c99e2cde093c8aae7e27f15b43b454fded0b00"
ROOT = io.ROOT / "rtm-dory2-offset-21c99e2cd"
COLUMNS = ["minDisagreement", "maxDisagreement", "minErrors", "maxErrors"]
META = {
    "registration": REG,
    "order": "scores[6],goal[6],truth[3] lexicographic",
    "columns": COLUMNS,
    "scores": [-1, 0, 1],
    "past": 3,
    "current": 3,
    "rows": 3**6 * 2**9,
}


def bounds(scores, goal, truth):
    """Extrema per budget for a single threshold shared by both panels."""
    if (
        any(not isinstance(v, np.ndarray) or v.ndim != 2 for v in (scores, goal, truth))
        or scores.dtype != np.float64
        or goal.dtype != bool
        or truth.dtype != bool
        or not np.isfinite(scores).all()
        or scores.shape != goal.shape
        or not len(scores)
        or len(scores) != len(truth)
        or not 0 < truth.shape[1] < scores.shape[1]
    ):
        raise ValueError("Require finite scores, old/new decisions and new answers")
    n, w = scores.shape
    m = truth.shape[1]
    p = w - m
    # Start all-positive, then flip tied scores together as the threshold rises.
    order = scores.argsort(axis=1)
    sorted_s = np.take_along_axis(scores, order, axis=1)
    row, cut = np.nonzero(
        np.column_stack(
            (np.ones(n, bool), sorted_s[:, :-1] != sorted_s[:, 1:], np.ones(n, bool))
        )
    )

    def counts(labels, start, finish):
        step = np.zeros((n, w), np.int64)
        step[:, start:finish] = np.where(labels, 1, -1)
        delta = np.take_along_axis(step, order, axis=1)
        return (np.column_stack(((~labels).sum(axis=1), delta)).cumsum(axis=1))[
            row, cut
        ]

    prior = counts(goal[:, :p], 0, p)

    def limits(loss):
        low = np.full((n, p + 1), m + 1, np.int64)
        high = np.full_like(low, -1)
        np.minimum.at(low, (row, prior), loss)
        np.maximum.at(high, (row, prior), loss)
        np.minimum.accumulate(low, axis=1, out=low)
        np.maximum.accumulate(high, axis=1, out=high)
        low[high == -1] = -1
        return low, high

    return np.stack(
        (*limits(counts(goal[:, p:], p, w)), *limits(counts(truth, p, w))), axis=-1
    )


def cases():
    for start in range(0, META["rows"], 8192):
        ix = np.arange(start, min(start + 8192, META["rows"]))
        scores = ((ix[:, None] // 512 // (3 ** np.arange(5, -1, -1))) % 3 - 1).astype(
            np.float64
        )
        bits = ((ix[:, None] >> np.arange(8, -1, -1)) & 1).astype(bool)
        yield start, scores, bits[:, :6], bits[:, 6:]


def capture(folder):
    table = np.concatenate([bounds(s, g, t) for _, s, g, t in cases()])
    io.save(folder / "offset.json", META, {"bounds": table})


def grid(folder, seal):
    from rtm_repair_memodaydory_offsetcheck import audit

    path = folder / "offset.json"
    raw = io.load(path, seal)
    if (
        json.loads(path.read_text())
        != {**META, "raw": io.sha(path.with_suffix(".npz"))}
        or set(raw) != {"bounds"}
        or raw["bounds"].shape != (META["rows"], 4, 4)
        or raw["bounds"].dtype != np.int64
    ):
        raise ValueError("Unexpected synthetic panel")
    table = raw["bounds"]
    for start, s, g, t in cases():
        # Verify the sealed row order without reusing the mixed-radix decoder.
        digits = np.unravel_index(np.arange(start, start + len(s)), (3,) * 6 + (2,) * 9)
        np.testing.assert_array_equal(
            np.stack(digits, axis=1), np.column_stack((s + 1, g, t))
        )
        audit(s, g, t, table[start : start + len(s)])

    kept = table[table[:, 0, 0] >= 0]

    rtm_errors = np.concatenate([(g[:, 3:] != t).sum(1) for _, s, g, t in cases()])
    rtm_errors = rtm_errors[table[:, 0, 0] >= 0]

    def first_budget(match):
        return np.bincount(
            np.where(match.any(1), match.argmax(1), 4), minlength=5
        ).tolist()

    def summary(col):
        loss = kept[:, 0, col] - kept[:, -1, col]
        return {
            "firstUnrestrictedBest": first_budget(kept[:, :, col] == kept[:, -1:, col]),
            "pastPenaltyHistogram": np.bincount(loss, minlength=4).tolist(),
            "irreducibleHistogram": np.bincount(kept[:, -1, col], minlength=4).tolist(),
            "unattainableWithRetentionOnly": int(
                ((kept[:, 0, col] > 0) & (kept[:, -1, col] == 0)).sum()
            ),
        }

    return {
        "registration": REG,
        "seal": seal,
        "rows": len(table),
        "preservable": len(kept),
        "imitation": summary(0),
        "accuracy": summary(2),
        "firstBudgetAtLeastRTM": first_budget(kept[:, :, 2] <= rtm_errors[:, None]),
        "inexactButPerfectTruthWithRetention": int(
            ((kept[:, 0, 0] > 0) & (kept[:, 0, 2] == 0)).sum()
        ),
        "exactButImperfectTruthWithRetention": int(
            ((kept[:, 0, 0] == 0) & (kept[:, 0, 2] > 0)).sum()
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("capture", "grid", "physical"):
        sub = modes.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name != "capture":
            sub.add_argument("seal")
        if name == "physical":
            sub.add_argument("grid_seal")
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        if args.mode == "grid":
            result = grid(args.folder, args.seal)
        else:
            from rtm_repair_memodaydory_offsetaudit import physical

            result = physical(args.folder, args.seal, args.grid_seal)
        print(json.dumps(result, allow_nan=False, sort_keys=True))
