"""Post-seal envelope for one response per row on the 17-path CPU panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_boundwrite_check import check as independent
from rtm_repair_memodaydory_boundwrite_prepare import TEST
from rtm_repair_memodaydory_boundwrite_run import DIRECT
from rtm_repair_memodaydory_boundwrite_score import evaluate
from rtm_repair_memodaydory_mistake_prepare import targets


def ceiling(scores, truth, paths):
    if (
        scores.ndim != 2
        or scores.shape[1:] != truth.shape
        or truth.dtype != np.bool_
        or not np.isfinite(scores).all()
        or not paths
    ):
        raise ValueError("Expected finite grades and a nonempty path subset")
    if min(paths) < 0 or max(paths) >= len(scores):
        raise ValueError("Unknown path")
    a = scores[list(paths)]
    won = ((a > 0) == truth).any(axis=0)
    lo, hi = a.min(0), a.max(0)
    # Every convex combination on a row falls in this closed interval.
    np.testing.assert_array_equal(won, np.where(truth, hi > 0, lo <= 0))
    return {
        "paths": list(paths),
        "upper": int(won.sum()),
        "miss": np.flatnonzero(~won).tolist(),
    }


def report(folder, digest):
    raw = io.load(folder / "boundwrite.json", digest)
    check = json.loads((folder / "check.json").read_text())
    if check != independent(raw, evaluate(raw)):
        raise ValueError("Perform independent scoring first")
    overlap = json.loads((folder / "overlap.json").read_text())
    if not overlap["verified"] or overlap["source"] != digest:
        raise ValueError("Mismatched paired report")
    truth, conflict, english = targets(TEST)
    y = truth.reshape(-1)
    scores = raw["scores"].reshape(17, -1)
    choices = {
        "all": range(17),
        "internal": [3, 6, 9, 12],
        "candidateOrBase": [0, 12],
        "direct": DIRECT,
    }
    bounds = {k: ceiling(scores, y, v) for k, v in choices.items()}
    examples = []
    for i in bounds["all"]["miss"]:
        pair, source = divmod(i, 2)
        examples.append(
            {
                "flat": i,
                "pair": pair,
                "source": "AB"[source],
                "target": bool(y[i]),
                "conflict": bool(conflict.flat[pair]),
                "english": bool(english.flat[pair]),
                "low": float(scores[:, i].min()),
                "high": float(scores[:, i].max()),
                "otherLow": float(scores[:, i ^ 1].min()),
                "otherHigh": float(scores[:, i ^ 1].max()),
            }
        )
    time = raw["ns"]
    diff = time[12] - time[check["bestDirect"]]
    return {
        "source": digest,
        "postHoc": True,
        "bounds": bounds,
        "examples": examples,
        "timeDeltaNs": diff.tolist(),
        "omittingBatchDeltaNs": (diff.sum() - diff).tolist(),
        "cosineMin": raw["cosine"].min((1, 2)).tolist(),
        "cosineMax": raw["cosine"].max((1, 2)).tolist(),
        "directionChanged": overlap["changed"][13:15],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    a = parser.parse_args()
    print(json.dumps(report(a.folder, a.digest), sort_keys=True, allow_nan=False))
