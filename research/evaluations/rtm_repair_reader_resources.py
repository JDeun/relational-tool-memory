"""Render the resource table from frozen GB10 timings and validated counts."""

import csv
import sys

import numpy as np
import rtm_repair_memodayconfidencecost_qwen as batch
import rtm_repair_memodayconfidenceprompt_qwen as prompt
import rtm_repair_memodaymatchedprompt_qwen as matched


def rows():
    for module, start, size in (
        (batch, 9371, 512),
        (prompt, 9375, 1),
        (matched, 9379, 1),
    ):
        result = module.read(start + 2)
        validation = module.read(start + 3)
        if not validation["reproduced"] or not result["valid"].all():
            raise ValueError("Unverified timing panel")
        for i, model in enumerate(("Qwen3.5-0.8B-Base", "Gemma-4-E2B")):
            raw = module.read(start + i)
            for j, arm in enumerate(module.ARMS):
                samples = raw["ns"][..., j, :].reshape(-1, 3)
                wall = samples[:, 0] / 1e6
                cpu = samples[:, 1] / 1e6
                peak = samples[:, 2].max() / 2**20
                count = len(wall)
                stats = result["mean"][i, j]
                hits = round(stats[0] * (count if size == 512 else 1))
                total = wall.sum()
                np.testing.assert_allclose(
                    [
                        wall.mean(),
                        np.percentile(wall, 95),
                        cpu.mean(),
                        peak,
                        total / hits,
                    ],
                    [*stats[1:5], stats[5] / (1000 if size == 512 else 1)],
                    rtol=1e-10,
                    atol=1e-10,
                )
                tokens = (
                    raw["tokens"][:, j].sum(0).tolist() if "tokens" in raw else [""] * 3
                )
                yield [
                    start + i,
                    model,
                    arm,
                    count,
                    size,
                    hits,
                    *[
                        f"{v:.6f}"
                        for v in (
                            total,
                            np.median(wall),
                            wall.mean(),
                            np.percentile(wall, 95),
                            wall.max(),
                            cpu.mean(),
                            peak,
                            1e3 * count / total,
                            1e3 * hits / total,
                            total / hits,
                        )
                    ],
                    *tokens,
                ]


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["stage", "model", "arm", "calls", "decisions_per_call", "correct_total", "wall_total_ms", "p50_ms", "mean_ms", "p95_ms", "max_ms", "cpu_mean_ms", "peak_extra_mib", "calls_per_sec", "correct_per_sec", "ms_per_correct", "reports_total", "tokens_total", "padded_tokens_total"]
    )
    writer.writerows(rows())


if __name__ == "__main__":
    main()
