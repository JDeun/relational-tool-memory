"""R9139. Cost of selective confirmation relative to two fixed budgets."""

import numpy as np
import rtm_repair_memodayreadcost_measure as data


def ratios(t):
    return np.stack(
        [t[..., clock, 2] / t[..., clock, arm] for arm in (1, 0) for clock in (0, 1)],
        axis=-1,
    )


def grade(raw):
    summaries = []
    for span in (slice(0, 3), slice(3, 4)):
        wall, cpu, calls = (
            raw[key][:, span].reshape(-1, 3) for key in ("wall", "cpu", "counts")
        )
        summaries.append(
            np.stack(
                [
                    wall.mean(0),
                    cpu.mean(0),
                    np.median(wall, 0),
                    np.percentile(wall, 95, axis=0),
                    calls.mean(0),
                    calls.mean(0) - 5,
                ],
                axis=-1,
            )
        )
    summary = np.stack(summaries)
    layouts = np.stack([raw[key][:, :3].sum((1, 2)) for key in ("wall", "cpu")], axis=1)
    ratio = ratios(layouts.sum(0))
    draw = np.random.default_rng(913905).integers(16, size=(4096, 16))
    ci = np.quantile(ratios(layouts[draw].sum(1)), [0.025, 0.975], axis=0).T
    passed = (
        (ratio[:2] <= 0.9).all()
        and (ci[:2, 1] < 1).all()
        and summary[0, 2, 3] <= summary[0, 1, 3] * 1.05
    )
    return {"summary": summary, "ratio": ratio, "ci": ci, "passed": np.asarray(passed)}


def report():
    return {
        "run": 9139,
        "registration": data.REG,
        "sources": [data.PINS[9138]],
        "seed": 913905,
        "arms": data.ARMS,
        "layout": "Primary and two-exception summary by arm: mean elapsed, mean CPU, median elapsed, p95 elapsed (ns), mean sites and rounds. Ratios of total elapsed and CPU for selective vs best then vs stop with 95 percent paired layout intervals.",
    }, grade(data.read(9138))


if __name__ == "__main__":
    data.io.save(data.file(9139, "score"), *report())
