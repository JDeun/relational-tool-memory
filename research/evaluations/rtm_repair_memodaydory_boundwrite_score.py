"""Post-seal scorecard. Compare a constrained writer with matched controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_boundwrite_check import check
from rtm_repair_memodaydory_boundwrite_fit import prepare
from rtm_repair_memodaydory_boundwrite_prepare import TEST
from rtm_repair_memodaydory_boundwrite_run import DIRECT, QUESTIONS, expected, schedule
from rtm_repair_memodaydory_mistake_prepare import targets


def evaluate(raw):
    np.testing.assert_array_equal(raw["order"], schedule(), strict=True)
    scores = raw["scores"]
    if (
        scores.shape != (17, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Incomplete FP32 capture")
    for name in ("ns", "peak", "baseline", "lengths"):
        x = raw[name]
        if (
            x.shape != ((8, 8) if name == "lengths" else (17, 8))
            or x.dtype != np.int64
            or (x <= 0).any()
        ):
            raise ValueError("Bad timing or memory")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Invalid RSS")
    for key in ("cosine", "normError"):
        a = raw[key]
        if a.shape != (2, 8, 8) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError("Missing write diagnostics")
    if (
        (abs(raw["cosine"]) > 1 + 1e-6).any()
        or (raw["normError"] < 0).any()
        or (raw["normError"] > 1e-5).any()
    ):
        raise ValueError("Invalid direction or unmatched norm")
    yes, conflict, english = targets(TEST)
    good = (scores > 0) == yes
    before = good[[0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 6, 12, 12, 4, 5]]

    def parts(mask, a=good):
        return np.stack([a[:, m].sum((1, 2)) for m in (mask, ~mask)], axis=1)

    by = parts(conflict)
    hits = by.sum(1).tolist()
    ns = raw["ns"]
    total = [sum(map(int, row)) for row in ns]
    peak = raw["peak"].max(1).tolist()
    direct = DIRECT
    best = min(direct, key=lambda j: (-hits[j], total[j], j))
    c = 12
    improved = hits[c] >= hits[6] + 2 and bool((by[c] >= by[6]).all())
    better = hits[c] > max(hits[0], hits[best])
    prior = hits[c] > hits[9]
    relation = hits[c] > max(hits[13], hits[14])
    cost = (
        min(hits[best], hits[c]) > 0
        and 20 * total[c] * hits[best] <= 21 * total[best] * hits[c]
        and 20 * peak[c] <= 21 * peak[best]
    )
    return {
        "hits": hits,
        "byType": by.tolist(),
        "language": parts(english).tolist(),
        "corrected": parts(conflict, good & ~before).tolist(),
        "harmed": parts(conflict, ~good & before).tolist(),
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
        "bestDirect": best,
        "improved": improved,
        "moreCorrect": better,
        "relation": relation,
        "abovePlain": prior,
        "cosineMean": raw["cosine"].mean((1, 2)).tolist(),
        "normMaxError": raw["normError"].max((1, 2)).tolist(),
        "cost": cost,
        "superior": improved and better and prior and cost,
    }


def report(folder, digest, verify):
    path = folder / "boundwrite.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if io.sha(folder / "questions.npz") != QUESTIONS:
        raise ValueError("Unexpected questions")
    weights = io.sha(folder / "frozen.npz")
    if any(info.get(k) != v for k, v in expected(weights).items()):
        raise ValueError("Mismatched physical inputs")
    fit = json.loads((folder / "fit.json").read_text())
    if (
        fit["coefficients"] != weights
        or prepare(folder, True)["coefficients"] != weights
    ):
        raise ValueError("Different fitted weights")
    if verify:
        return check(raw, json.loads((folder / "scores.json").read_text()))
    return evaluate(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["score", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    a = parser.parse_args()
    print(
        json.dumps(
            report(a.folder, a.digest, a.command == "verify"),
            allow_nan=False,
            sort_keys=True,
        )
    )
