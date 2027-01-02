"""Post-seal scorecard. Candidate and reference differ in their training loss."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_check import check
from rtm_repair_memodaydory_mistake_fit import prepare
from rtm_repair_memodaydory_mistake_prepare import TEST, targets
from rtm_repair_memodaydory_mistake_run import expected, schedule


def evaluate(raw):
    np.testing.assert_array_equal(raw["order"], schedule(), strict=True)
    scores = raw["scores"]
    if (
        scores.shape != (14, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Incomplete FP32 capture")
    for name in ("ns", "peak", "baseline", "lengths"):
        x = raw[name]
        if (
            x.shape != ((8, 8) if name == "lengths" else (14, 8))
            or x.dtype != np.int64
            or (x <= 0).any()
        ):
            raise ValueError("Bad timing or memory")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Invalid RSS")
    yes, conflict, english = targets(TEST)
    good = (scores > 0) == yes
    before = good[[0, 1, 2, 3, 4, 1, 2, 3, 4, 5, 6, 7, 8, 11]]

    def parts(mask, a=good):
        return np.stack([a[:, m].sum((1, 2)) for m in (mask, ~mask)], axis=1)

    by = parts(conflict)
    hits = by.sum(1).tolist()
    ns = raw["ns"]
    total = [sum(map(int, row)) for row in ns]
    peak = raw["peak"].max(1).tolist()
    direct = (1, 2, 4, 5, 6, 8, 9, 10, 12)
    best = min(direct, key=lambda j: (-hits[j], total[j], j))
    c = 11
    improved = hits[c] >= hits[7] + 2 and bool((by[c] >= by[7]).all())
    better = hits[c] > max(hits[0], hits[best])
    prior = hits[c] > hits[3]
    relation = hits[c] > hits[13]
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
        "betterThanPrior": prior,
        "cost": cost,
        "superior": improved and better and prior and relation and cost,
    }


def report(folder, digest, verify):
    path = folder / "mistake.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    source = io.sha(folder / "train.json")
    weights = io.sha(folder / "weights.npz")
    if any(info.get(k) != v for k, v in expected(weights).items()):
        raise ValueError("Mismatched physical inputs")
    if prepare(folder, source, True)["coefficients"] != weights:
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
