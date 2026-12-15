"""Audit the available information in two physical competing-relation trials."""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import mean

from rtm_learned_competing_readout import shifted
from rtm_learned_source_acquisition import seal
from rtm_partial_source_information import marginal_counts, posterior, value_of_reading
from rtm_sparse_policy_transfer import TARGETS


def prefix(records):
    visible = [{} for _ in range(4)]
    for row in records:
        *roles, a, b, malformed = row["descriptor"]
        if malformed:
            visible[roles.index(1)][a + 2 * b] = row["rejected"]
    return visible


def exact_states(visible, maximum_changes):
    anchors = [records if i not in TARGETS else {0: records[0]} for i, records in enumerate(visible)]
    all_nominal = posterior(anchors, shifted=False)
    states = []

    def keep(bits):
        return all(bits[4 * kind + cell] == value for kind, records in enumerate(visible) for cell, value in records.items())

    # Each family has equal mass. Single and double changes each have three equally likely members.
    # The simulator's nominal target likelihood has denominator 200**6 and independent targets use 2**6 tables.
    disconnected_mass = 3 * 200 ** 6 // 64
    for bits, nominal_mass in all_nominal:
        if keep(bits):
            states.append((bits, 3 * nominal_mass, "persistent"))
            states.append((bits, disconnected_mass, "independent"))
        for changes in range(1, maximum_changes + 1):
            for axes in combinations(range(3), changes):
                variant = (*bits[:8], *shifted(bits[8:12], axes), *shifted(bits[12:], axes))
                if keep(variant):
                    states.append((variant, nominal_mass, f"change/{changes}"))
    assert states
    return states


def separate(states, action, outcome):
    return [entry for entry in states if entry[0][action] == outcome]


def total_mass(states):
    return sum(mass for _, mass in states)


def risk(states, requests):
    total = total_mass(states)
    counts = marginal_counts(states, requests)
    return Fraction(sum(count * (total - count) for count in counts.values()), total ** 2 * len(requests))


def possible_gains(states, actions, requests):
    if not actions:
        return {}
    counts = marginal_counts(states, set(requests).union(actions))
    total = total_mass(states)
    return {action: value_of_reading(states, requests, action, counts, total) for action in actions}


def optimal_two(states, actions, requests, initial_gains):
    total = total_mass(states)
    options = []
    for action, gain in initial_gains.items():
        available = [other for other in actions if other != action]
        future = Fraction(0)
        for value in (0, 1):
            branch = separate(states, action, value)
            if branch:
                second = max(possible_gains(branch, available, requests).values(), default=Fraction(0))
                future += Fraction(total_mass(branch), total) * second
        options.append(gain + future)
    return max(options)


def inspect(row, run):
    visible = prefix(row["initialRecords"])
    if run == 480:
        requests = row["points"]
        chosen = row["selected"]["competing"]
        observed = row["results"]["competing"]["observed"]
        forecasts = {name: row["results"]["competing"][name] for name in ("forecast", "persistMatched", "nativeMatched")}
    else:
        requests = row["queries"]
        chosen = row["selected"]
        observed = row["observed"]
        forecasts = {name: values["forecast"] for name, values in row["forecasts"].items()}
        forecasts["native"] = row["native"]
    options = row["approved"]
    assert chosen in options and not set(options).intersection(requests)
    tagged = exact_states(visible, run - 479)
    states = [(bits, mass) for bits, mass, _ in tagged]
    gains = possible_gains(states, options, requests)
    best_one = max(gains.values())
    best_two = optimal_two(states, options, requests, gains)
    conditioned = separate(states, chosen, observed)
    mass = total_mass(conditioned)
    initial_risk = risk(states, requests)
    later_risk = risk(conditioned, requests)
    chosen_branches = [separate(states, chosen, value) for value in (0, 1)]
    expected_risk = sum(Fraction(total_mass(branch), total_mass(states)) * risk(branch, requests)
                        for branch in chosen_branches if branch)
    assert initial_risk - expected_risk == gains[chosen] and best_one <= best_two <= initial_risk
    groups = {}
    for bits, weight, family in tagged:
        if bits[chosen] == observed:
            groups.setdefault(family, []).append((bits, weight))
    known_family_risk = sum(Fraction(total_mass(branch), mass) * risk(branch, requests) for branch in groups.values())
    assert known_family_risk <= later_risk
    approved_remaining = [action for action in options if action != chosen]
    more_reading = max(possible_gains(conditioned, approved_remaining, requests).values(), default=Fraction(0))
    q = [count / mass for count in marginal_counts(conditioned, requests).values()]
    regret = {name: mean((forecast - true) ** 2 for forecast, true in zip(values, q, strict=True))
              for name, values in forecasts.items()}
    return {"world": row["world"], "initialRisk": float(initial_risk), "recordedChoiceGain": float(gains[chosen]),
            "bestOneGain": float(best_one), "bestTwoGain": float(best_two), "secondGainAfterOptimalPlan": float(best_two - best_one),
            "additionalGainAfterObservedReading": float(more_reading), "familyInformationGainAfterObservedReading": float(later_risk - known_family_risk),
            "expectedReadoutRegrets": regret}


def audit(report):
    run = report["run"]
    assert run in (480, 481)
    # Neither the true group nor the held outcomes is part of the audited information set.
    sealed = [{k: v for k, v in row.items() if k not in ("group", "labels")} for row in report["rows"]]
    assert seal(sealed) == report["forecastCommitment"]
    rows = [inspect(row, run) for row in sealed]
    keys = [key for key in rows[0] if key not in ("world", "expectedReadoutRegrets")]
    return {"sourceRun": run, "worlds": len(rows), "summary": {key: mean(row[key] for row in rows) for key in keys},
            "readoutRegrets": {arm: mean(row["expectedReadoutRegrets"][arm] for row in rows)
                               for arm in rows[0]["expectedReadoutRegrets"]}, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps({"run": 482, "datasets": [audit(json.loads(path.read_text())) for path in args.report]}, indent=2, sort_keys=True))
