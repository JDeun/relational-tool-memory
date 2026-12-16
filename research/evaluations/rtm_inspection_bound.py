"""Post-hoc information bounds on inspection timing and on forecasting after inspection."""

from pathlib import Path
from statistics import fmean

import numpy as np
import rtm_budget_trial as trial
import torch
from rtm_internal_readout_oracle import oracle_probability

from rtm_model.revision_evidence import digest


def scope_bounds(weights, scope, cases, changed):
    history = trial.trial.calibration_masks(scope["meta"], scope["events"], scope["split"], scope["group"])
    first = weights.posterior(history)[0]
    inspections = trial.Inspections(scope, None)
    joint, _ = trial.budget.dr.trust.observations(weights, inspections.surveys)
    forward = trial.budget.dr.stream(first, weights.prior, 4, 1 / 32, 1 / 4, 0.25, waiting_phases=1)
    state, _ = next(forward)
    group = scope["group"]
    start, end, other = trial.trial.excursion(trial.trial.domain(scope["split"]), group)
    floors, benefits, costs, choice = [], [], [], []
    for i, (gate, route, target, before) in enumerate(inspections.surveys):
        episode = scope["rows"][i]["episode"]
        kind = other if changed and start <= i < end else group
        known, seen = before[route]
        point = inspections.requests[i][2]
        bit = 1 << point
        q = oracle_probability(gate, route, target, (known, seen), kind, episode)
        p = (
            float(bool(seen & bit))
            if known & bit
            else oracle_probability(gate, route, point, (known, seen), kind, episode)
        )
        prior = state @ joint[i]
        prior = prior / prior.sum()
        marginal = float(prior[1::2].sum())
        address = 1 + [k for k in range(4) if k != target].index(point)
        one = (torch.arange(16) & (1 << address)) != 0
        inspected = cases[i]["selected"]["gain"]
        choice.append(inspected)
        mean = variance = excess = 0.0
        for result, probability in enumerate((1 - p, p)):
            if probability == 0:
                continue
            observed = (known | bit, seen | (bit if result else 0))
            truth = oracle_probability(gate, route, target, observed, kind, episode)
            subset = prior[one if result else ~one]
            prediction = float(subset[1::2].sum() / subset.sum())
            mean += probability * truth
            variance += probability * truth * (1 - truth)
            excess += probability * (prediction - truth) ** 2
        assert abs(mean - q) < 1e-12
        floor = q * (1 - q)
        floors.append(floor)
        benefits.append(floor - variance)
        costs.append(excess if inspected else (marginal - q) ** 2)
        if inspected:
            actual = inspections[i]
            subset = prior[one if actual else ~one]
            forecast = float(subset[1::2].sum() / subset.sum())
            evidence = joint[i][:, one if actual else ~one].sum(1)
        else:
            forecast = marginal
            evidence = joint[i].sum(1)
        assert abs(forecast - cases[i]["direct"]["gain"]) < 1e-12
        state, _ = forward.send(evidence)
    assert min(benefits) >= -1e-12 and sum(choice) == 32
    selected = fmean(floors) - sum(g for g, b in zip(benefits, choice, strict=True) if b) / 64
    best = fmean(floors) - sum(sorted(benefits)[-32:]) / 64
    assert best <= selected + 1e-12
    return {
        "noInspection": fmean(floors),
        "full": fmean(floors) - fmean(benefits),
        "bestHalf": best,
        "actualHalfPerfectReadout": selected,
        "expectedActual": selected + fmean(costs),
        "timingGap": selected - best,
        "readoutGap": fmean(costs),
    }


def main():
    torch.set_num_threads(1)
    archive = trial.fresh.read(Path("research/results/rtm-autoresearch-729-budget-evidence.json.gz"))
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    weights = trial.decoder.RevisionWeights.load(trial.decoder.plan.WEIGHTS)
    data = sealed["data"]
    reports = {}
    for pair, run in enumerate(trial.DYNAMIC):
        trial.trial.select_fixture(run)
        rows = []
        for i, scope in enumerate(data["groups"][str(run)]):
            start = 1024 * pair + 64 * i
            rows.append(scope_bounds(weights, scope, data["cases"][start : start + 64], pair == 0))
        reports[str(run)] = {"scopes": rows, "mean": {k: fmean(x[k] for x in rows) for k in rows[0]}}
    summary = {k: float(np.mean([v["mean"][k] for v in reports.values()])) for k in reports["729"]["mean"]}
    trial.decoder.print_report(
        {"run": 731, "seal": archive["seal"], "cases": 2048, "reports": reports, "mean": summary}
    )


if __name__ == "__main__":
    main()
