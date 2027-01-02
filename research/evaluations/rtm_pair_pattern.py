"""R872. Match the cost of source checks against complete four-notice patterns."""

from itertools import product
from math import comb

import numpy as np
import rtm_pair_finite as trial
import torch

task = trial.task


def patterns(copy, error):
    rows = [[] for _ in range(3)]
    for bits in product(range(2), repeat=4):
        rows[min(sum(bits), 4 - sum(bits))].append(task.repeated.law(bits, copy, error).mean())
    for row in rows:
        np.testing.assert_allclose(row, row[0], rtol=0, atol=1e-12)
    probabilities = np.array([sum(row) for row in rows])
    np.testing.assert_allclose(probabilities.sum(), 1, rtol=0, atol=1e-12)
    return probabilities


def complete(n):
    def likelihood(chances):
        a, b, c = chances
        return [
            comb(n, i) * comb(n - i, j) * c**i * b**j * a ** (n - i - j)
            for i in range(n + 1)
            for j in range(n - i + 1)
        ]

    table = np.array([likelihood(patterns(*args)) for args in task.WORLDS.values()])
    np.testing.assert_allclose(table.sum(1), 1, rtol=0, atol=1e-12)
    grouped = np.add.reduceat(table, np.cumsum([0] + list(range(n + 1, 1, -1))), axis=1)
    np.testing.assert_allclose(grouped, trial.calibration(n, trial.rates("tie")), rtol=0, atol=1e-12)
    return table


def assess(pairs, y, novel):
    full = complete(64)
    baseline = trial.risks(pairs, y, full).mean(0)
    comparisons = {}
    for cost in (None, 3, 7, 15, 31):
        n = 64 if cost is None else 256 // (cost + 1)
        probs = trial.rates("tie" if cost is None else "verified")
        table = trial.calibration(n, probs)
        other = trial.risks(pairs, y, table).mean(0)
        delta = other - baseline
        bounds = task.repeated.pair.audit.bootstrap(delta.reshape(4, 4, 8).mean(-1))
        comparisons[str(cost) if cost else "tie"] = {
            "cases": n,
            "brier": float(other.mean()),
            "gainFull": float(delta.mean()),
            "bounds": bounds,
            "novel": float(delta[novel].mean()),
            "worldError": float(0.5 * table.min(0).sum()),
        }
    return {
        "fullBrier": float(baseline.mean()),
        "worldError": float(0.5 * full.min(0).sum()),
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    reports = {k: assess(*args) for k, args in zip(("827", "848"), task.repeated.panels(), strict=True)}
    winners = {}
    for key in ("tie", "3", "7", "15", "31"):
        bounds = [r["comparisons"][key]["bounds"] for r in reports.values()]
        winners[key] = (
            "full" if min(x[0] for x in bounds) > 0 else ("other" if max(x[1] for x in bounds) < 0 else "uncertain")
        )
    task.repeated.signed.b.decoder.print_report(
        {
            "run": 872,
            "newTargets": 0,
            "heldTargets": 2048,
            "simulated": True,
            "budget": 256,
            "panels": reports,
            "winners": winners,
            "pass": winners["tie"] == winners["31"] == "full" and winners["3"] == "other",
        }
    )
