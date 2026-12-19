"""Matched observations in two worlds with different target mechanisms."""

import math
from pathlib import Path
from statistics import fmean

import rtm_budget_trial as budget
import rtm_product_revision_prospective as trial
import torch
from rtm_internal_readout_oracle import oracle_probability

from rtm_model.revision_evidence import digest


def penalty(a, b):
    mean = (a + b) / 2
    shared = mean * (1 - mean)
    informed = (a * (1 - a) + b * (1 - b)) / 2
    gap = (a - b) ** 2 / 4
    assert math.isclose(shared - informed, gap, rel_tol=0, abs_tol=1e-12)
    return gap


def records(data, weights, *, describe=False):
    trial.select_fixture(729)
    for i, scope in enumerate(data["groups"]["729"]):
        group = scope["group"]
        start, stop, new = trial.excursion(trial.domain(scope["split"]), group)
        inspections = budget.Inspections(scope, None)
        cases = data["cases"][64 * i : 64 * i + 64]
        inputs = []
        for j, (gate, route, target, before) in enumerate(inspections.surveys):
            known, seen = before[route]
            if cases[j]["selected"]["gain"]:
                bit = 1 << inspections.requests[j][2]
                known |= bit
                if inspections[j]:
                    seen |= bit
            episode = scope["rows"][j]["episode"]
            if start <= j < stop:
                a = oracle_probability(gate, route, target, (known, seen), new, episode)
                b = oracle_probability(gate, route, target, (0, 0), group, episode)
                if describe:
                    point = inspections.requests[j][2] if cases[j]["selected"]["gain"] else None
                    inputs.append((a, b, gate, route, target, group, episode, point, seen))
                else:
                    inputs.append((a, b))
        assert len(inputs) == stop - start
        yield scope["meta"]["name"], inputs


def main():
    torch.set_num_threads(1)
    archive = budget.fresh.read(Path("research/results/rtm-autoresearch-729-budget-evidence.json.gz"))
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    # Reconstruct the common choices using non-target inputs only.
    weights = budget.decoder.RevisionWeights.load(budget.decoder.plan.WEIGHTS)
    budget.verify(sealed, weights, budget.DYNAMIC)
    rows = []
    values = []
    for name, pairs in records(sealed["data"], weights):
        gaps = [penalty(a, b) for a, b in pairs]
        values.extend(gaps)
        rows.append(
            {
                "scope": name,
                "active": len(pairs),
                "meanGap": fmean(gaps),
                "meanAbsoluteDifference": fmean(abs(a - b) for a, b in pairs),
            }
        )
    total = sum(values) / 1024
    budget.decoder.print_report(
        {
            "run": 732,
            "counterfactual": True,
            "seal": archive["seal"],
            "active": len(values),
            "requests": 1024,
            "meanWhenActive": fmean(values),
            "meanAcrossStream": total,
            "meetsValueThreshold": total >= 0.002,
            "scopes": rows,
        }
    )


if __name__ == "__main__":
    main()
