"""Score the physical comparison only after the two raw files are sealed."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_twostate_check import check
from rtm_repair_memodaydory_twostate_prepare import design
from rtm_repair_memodaydory_twostate_run import EXPECTED, schedule


def targets():
    codes, layout = design()
    code = codes[layout // 4]
    conflict = layout // 2 % 2 == code // 4
    yes = np.where(
        conflict[..., None],
        np.arange(2) == code[..., None] % 2,
        code[..., None] // 2 % 2 == 1,
    )
    return yes, conflict, layout % 2 == 0


def evaluate(raw):
    np.testing.assert_array_equal(raw["order"], schedule(), strict=True)
    scores = raw["scores"]
    if (
        scores.shape != (13, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected thirteen complete paths")
    for name in ("ns", "peak", "baseline", "lengths"):
        a = raw[name]
        if (
            a.shape != ((8, 8) if name == "lengths" else (13, 8))
            or a.dtype != np.int64
            or (a <= 0).any()
        ):
            raise ValueError("Bad resource or input capture")
    if (raw["peak"] < raw["baseline"]).any():
        raise ValueError("Invalid peak RSS")
    yes, conflict, english = targets()
    right = (scores > 0) == yes
    previous = right[[0, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 4, 10]]

    def parts(mask, values=right):
        return np.stack([values[:, m].sum((1, 2)) for m in (mask, ~mask)], axis=1)

    by = parts(conflict)
    hits = by.sum(1).tolist()
    ns = raw["ns"]
    totals = [sum(map(int, row)) for row in ns]
    peak = raw["peak"].max(1).tolist()
    direct = (1, 2, 4, 5, 6, 8, 9, 11)
    best = min(direct, key=lambda j: (-hits[j], totals[j], j))
    improved = hits[10] >= hits[3] + 2 and bool((by[10] >= by[3]).all())
    better = hits[10] > max(hits[best], hits[0])
    specific = hits[10] > hits[7]
    relation = hits[10] > hits[12]
    cost = (
        min(hits[10], hits[best]) > 0
        and 20 * totals[10] * hits[best] <= 21 * totals[best] * hits[10]
        and 20 * peak[10] <= 21 * peak[best]
    )
    return {
        "hits": hits,
        "byType": by.tolist(),
        "language": parts(english).tolist(),
        "corrected": parts(conflict, right & ~previous).tolist(),
        "harmed": parts(conflict, ~right & previous).tolist(),
        "seconds": [v / 1e9 for v in totals],
        "perCorrect": [
            v / (1e9 * h) if h else None for v, h in zip(totals, hits, strict=True)
        ],
        "medianSeconds": (np.median(ns, axis=1) / 1e9).tolist(),
        "p95Seconds": (np.quantile(ns, 0.95, axis=1) / 1e9).tolist(),
        "minSeconds": (ns.min(1) / 1e9).tolist(),
        "maxSeconds": (ns.max(1) / 1e9).tolist(),
        "peakMiB": [v / 2**20 for v in peak],
        "extraMiB": ((raw["peak"] - raw["baseline"]).max(1) / 2**20).tolist(),
        "bestDirect": best,
        "improved": improved,
        "moreCorrect": better,
        "specific": specific,
        "relation": relation,
        "cost": cost,
        "superior": improved and better and specific and relation and cost,
    }


def report(folder, digest, verify):
    path = folder / "twostate.json"
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in EXPECTED.items()) or any(
        io.sha(folder / (k + ".npz")) != EXPECTED[k] for k in ("weights", "questions")
    ):
        raise ValueError("Mismatched provenance")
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
            sort_keys=True,
            allow_nan=False,
        )
    )
