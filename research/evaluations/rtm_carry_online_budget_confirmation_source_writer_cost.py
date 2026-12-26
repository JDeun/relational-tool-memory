"""Measure local direct baselines, isolating table construction from model runs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_all_times as broad
import rtm_carry_online_budget_confirmation_source_readout as head
import rtm_carry_online_budget_confirmation_source_recurrent as core

REG = "84290110a6a0e5e1e436d98aed79ecfdd1ac8a7d"
FREQUENCY = "ed180391e4d937646e6ce8aaaa536ef60bbe551175be1cb249a48a7449a6451a"
TARGET = "f785af69f6a819a093f8ed7996d61afeec3311daf44b3d929c48123a2266c33a"
N = 21
STEPS = ("broad", "features", "fit", "apply")


def benchmark(grid, q, counts):
    # Signature weights are fixed across all examples and precomputed once.
    broad.posterior(grid, q)
    elapsed = []
    for _ in range(N):
        t = perf_counter()
        p = broad.posterior(grid, q)
        u = perf_counter()
        features = head.raw_features(grid)
        v = perf_counter()
        w = head.fit(features, counts, p)
        t2 = perf_counter()
        prediction = head.predict(features, w)
        t3 = perf_counter()
        elapsed.append((u - t, v - u, t2 - v, t3 - t2))
    return np.array(elapsed), p, prediction


def run(folder):
    a = folder / "rtm-autoresearch-5645-confirmation-source-retune.npz"
    b = folder / "rtm-autoresearch-5651-confirmation-source-expanded.npz"
    if core.sha(a) != FREQUENCY or core.sha(b) != TARGET:
        raise ValueError("Unknown material")
    stats = []
    with np.load(a) as f, np.load(b) as ref:
        np.testing.assert_array_equal(f["counts"], ref["trainingCounts"])
        for i, q in enumerate(f["rates"]):
            dt, broadp, distilled = benchmark(f["grid"], q, f["counts"][i])
            stats.append(dt)
            for n in ("qwen", "gemma"):
                expected = ref[n + "_predictions"][i]
                np.testing.assert_allclose(broadp, expected[6], rtol=0, atol=1e-12)
                np.testing.assert_allclose(distilled, expected[4], rtol=0, atol=1e-12)
    results = np.stack(stats)
    return {
        "run": 5657,
        "registration": REG,
        "sources": [FREQUENCY, TARGET],
        "steps": STEPS,
        "rows": 2673,
        "axes": "seed repeat step, seconds on local host. Warm signature prior. No decisions or calibration.",
        "seconds": results.tolist(),
        "median": np.median(results, axis=(0, 1)).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    doc = run(args.folder)
    if args.save:
        with args.save.open("x") as fp:
            fp.write(
                json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
        print(core.sha(args.save))
    print(doc["median"])
