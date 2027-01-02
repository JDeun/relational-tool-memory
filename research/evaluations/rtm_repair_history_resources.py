"""Render 9-step session resources without treating repeated timings as new decisions."""

import csv
import sys

import numpy as np
import rtm_repair_memodayfusedtrust_qwen as trial
from rtm_repair_memodaypolyhistory_audit import expectations

FIELDS = [
    "stage",
    "model",
    "arm",
    "records",
    "reps",
    "decisions",
    "correct",
    "first_stage_ms",
    "edits_ms",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "max_ms",
    "cpu_mean_ms",
    "peak_extra_mib",
    "retained_cache_mib",
    "retained_log_bytes",
    "correct_per_sec",
    "us_per_correct",
]


def rows():
    _, truth = expectations()
    results = trial.read(9451)
    check = trial.read(9452)
    if not check["reproduced"] or not check["valid"].all():
        raise ValueError("Use only verified runs")
    for i, model in enumerate(("Qwen3.5-0.8B-Base", "Gemma-4-E2B")):
        run = 9449 + i
        raw = trial.read(run)
        hits = (raw["scores"] > 0) == truth.reshape(32, 16)
        for k, size in enumerate((512, 8192, 131072)):
            for a, arm in enumerate(trial.ARMS):
                ns = raw["ns"][:, k, a]
                wall = ns[:, :, 0].sum(1) / 1e6
                cpu = ns[:, :, 1].sum(1).mean() / 1e6
                peak = ns[:, :, 2].max()
                setup = ns[:, 0, 0].mean() / 1e6
                edits = ns[:, 1:, 0].sum(1).mean() / 1e6
                avg = wall.mean()
                p95 = np.percentile(wall, 95)
                retained, cache = results["storage"][i, k, a]
                np.testing.assert_allclose(
                    [avg, p95, cpu, setup, edits],
                    results["ms"][i, k, a],
                    rtol=0,
                    atol=1e-9,
                )
                np.testing.assert_equal(peak, results["peak"][i, k, a])
                correct = hits[k, a].sum()
                metrics = (
                    setup,
                    edits,
                    avg,
                    np.median(wall),
                    p95,
                    wall.max(),
                    cpu,
                    peak / 2**20,
                    cache / 2**20,
                )
                yield [
                    run,
                    model,
                    arm,
                    size,
                    len(wall),
                    hits[k, a].size,
                    correct,
                    *[f"{x:.6f}" for x in metrics],
                    retained,
                    f"{1000 * correct / avg:.6f}",
                    f"{1000 * avg / correct:.6f}" if correct else "",
                ]


def write(file):
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(rows())


if __name__ == "__main__":
    write(sys.stdout)
