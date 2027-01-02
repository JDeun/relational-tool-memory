"""After verified physical scoring, separate speed, correctness and peak RSS."""

import argparse
import json
from fractions import Fraction as F
from math import ceil
from numbers import Integral
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_sentinelscore import endpoints

REG = "6bf4a3474d0362655123077eb54fe8e4a488e010"


def compare(t, n, m, u, k, p):
    """Durations in ns, correct counts and peak bytes, candidate then comparator."""
    values = (t, n, m, u, k, p)
    if (
        not all(isinstance(x, Integral) for x in values)
        or min(t, u, m, p) <= 0
        or min(n, k) < 0
    ):
        raise ValueError("Expected positive time and RSS, nonnegative hits")
    t, n, m, u, k, p = map(int, values)
    if k and n:
        cost = F(t * k, u * n)
        time_cut = max(F(0), 1 - F(21, 20) / cost)
        if F(t, u) * F(k, n) != cost or (
            (cost <= F(21, 20)) != (n >= ceil(F(20 * t * k, 21 * u)))
        ):
            raise ArithmeticError("Inconsistent time bound")
    else:
        cost = time_cut = None
    return {
        "timeRatio": t / u,
        "inverseHits": k / n if k and n else None,
        "costRatio": float(cost) if cost is not None else None,
        "peakRatio": m / p,
        "needEqual": ceil(F(t * k, u)) if k else None,
        "need105": ceil(F(20 * t * k, 21 * u)) if k else None,
        "timeCut105": float(time_cut) if time_cut is not None else None,
        "peakCut105": float(max(F(0), 1 - F(21 * p, 20 * m))),
        "pass": bool(n and k and 20 * t * k <= 21 * u * n and 20 * m <= 21 * p),
    }


def summarize(hits, ns, peak, candidate, direct):
    if (
        hits.ndim != 2
        or hits.shape[1] != 8
        or any(a.shape != hits.shape or a.dtype != np.int64 for a in (hits, ns, peak))
        or (hits < 0).any()
        or (hits > 8).any()
        or (ns <= 0).any()
        or (peak <= 0).any()
        or not direct
        or len(set(direct)) != len(direct)
        or candidate in direct
        or not all(
            isinstance(i, Integral) and 0 < i < len(hits) for i in (*direct, candidate)
        )
    ):
        raise ValueError("Expected paired eight-batch measurements and distinct paths")

    def rows(omit):
        use = [b for b in range(8) if b != omit]
        return [
            (
                sum(map(int, ns[j, use])),
                sum(map(int, hits[j, use])),
                int(peak[j, use].max()),
            )
            for j in range(len(hits))
        ]

    def choose(r):
        return int(min(direct, key=lambda i: (-r[i][1], r[i][0], i)))

    full = rows(-1)
    best = choose(full)

    # For eight observations the 95th percentile interpolates 65:35 from
    # largest to next-largest. Scale by 20 for an exact integer comparison.
    def objective(i):
        t, n, m = full[i]
        a, b = sorted(map(int, ns[i]))[-2:]
        q = 7 * a + 13 * b
        np.testing.assert_allclose(
            q / 20, np.quantile(ns[i], 0.95), rtol=1e-14, atol=1e-5
        )
        return (-n, t, q, m)

    def dominates(i):
        x, y = objective(i), objective(candidate)
        return x != y and all(a <= b for a, b in zip(x, y, strict=True))

    better = [j for j in range(len(hits)) if dominates(j)]
    result = {
        "bestDirect": best,
        "full": compare(*full[candidate], *full[best]),
        "base": compare(*full[candidate], *full[0]),
        "dominators": better,
        "controlDominators": [j for j in better if j == 0 or j in direct],
        "fixed": [],
        "reselected": [],
    }
    for omit in range(8):
        r = rows(omit)
        for k, j in (("fixed", best), ("reselected", choose(r))):
            result[k].append({"reference": j, **compare(*r[candidate], *r[j])})
    for k in ("fixed", "reselected"):
        ratios = [v["costRatio"] for v in result[k] if v["costRatio"] is not None]
        result[k + "Passes"] = sum(v["pass"] for v in result[k])
        result[k + "Range"] = [min(ratios), max(ratios)] if ratios else None
    return result


def report(folder, digest):
    files = [
        stem
        for stem in ("mistake", "boundwrite")
        if (folder / (stem + ".json")).is_file()
    ]
    if len(files) != 1:
        raise ValueError("Need one sealed physical capture")
    stem = files[0]
    raw = io.load(folder / (stem + ".json"), digest)
    for name in ("scores", "check", "swap", "revert", "replicate"):
        if not (folder / (name + ".json")).is_file():
            raise ValueError("Finish scoring, restoration and repetition checks first")
    arms, s, yes, _ = endpoints(folder, digest)
    if stem == "mistake":
        c, direct = 11, (1, 2, 4, 5, 6, 8, 9, 10, 12)
        if len(arms) != 14 or arms[c] != "margin_rtm":
            raise ValueError("Different correction paths")
    else:
        from rtm_repair_memodaydory_boundwrite_run import DIRECT

        c, direct = 12, DIRECT
        if len(arms) != 17 or arms[c] != "boundedDrop_rtm":
            raise ValueError("Different constrained paths")
    counts = ((s > 0) == yes).sum((2, 3))
    result = summarize(counts, raw["ns"], raw["peak"], c, direct)
    primary = json.loads((folder / "scores.json").read_text())
    np.testing.assert_array_equal(counts.sum(1), primary["hits"])
    ref = result["bestDirect"]
    if ref != primary["bestDirect"] or result["full"]["pass"] != primary["cost"]:
        raise ValueError("Resource decision mismatch")
    for k, index in (("full", ref), ("base", 0)):
        for x, y in (
            ("seconds", "timeRatio"),
            ("peakMiB", "peakRatio"),
            ("perCorrect", "costRatio"),
        ):
            a, b = (primary[x][i] for i in (c, index))
            if a is None or b is None:
                if result[k][y] is not None:
                    raise ArithmeticError("Undefined unit cost")
            else:
                np.testing.assert_allclose(a / b, result[k][y], atol=0, rtol=1e-12)
    return {
        "registration": REG,
        "seal": digest,
        "arms": list(arms),
        "candidate": c,
        "study": stem,
        "hitsByBatch": counts.tolist(),
        "analysis": result,
        "verified": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest")
    a = parser.parse_args()
    print(json.dumps(report(a.folder, a.digest), sort_keys=True, allow_nan=False))
