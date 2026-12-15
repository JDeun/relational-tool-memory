"""Compare one extra source or target query without reading any held result."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np

import rtm_cross_tool_field_alignment as study
import rtm_six_field_acquisition as base

RUN = 577


def posterior(prior, source, target):
    source_weights = base.allowed(prior, source)
    joint = np.concatenate((source_weights, source_weights, source_weights, prior)) / 4
    for point, outcome in target:
        joint[study.RULES[:, point] != outcome] = 0.
    assert joint.sum() > 0
    return source_weights, joint / joint.sum()


def risk(weights, target):
    p = weights @ target
    return float(np.mean(p * (1 - p)))


def information(weights, target, alternatives):
    after, explained = 0., 0.
    baseline = weights @ target
    residual = risk(weights, target)
    mass_sum = 0.
    for likelihood in alternatives:
        weighted = weights * likelihood
        probability = float(weighted.sum())
        mass_sum += probability
        if probability:
            conditional = weighted / probability
            after += probability * risk(conditional, target)
            explained += probability * float(np.mean((conditional @ target - baseline) ** 2))
    assert abs(mass_sum - 1) <= 1e-12
    assert abs(residual - after - explained) <= 1e-12
    return explained


def counts(used):
    return tuple(point for point in base.PROBES if point not in {index for index, _ in used})


def design(prior, source, target, queries):
    source_weights, joint = posterior(prior, source, target)
    target_outcomes = study.RULES[:, queries]
    split_by_mode = np.eye(len(study.MODES)).repeat(len(base.TRUTH), axis=1)
    revealed_mode = information(joint, target_outcomes, split_by_mode)
    scores = {}
    for point in counts(source):
        column = base.TRUTH[:, point]
        independent = np.full(len(column), float(source_weights @ column))
        source_outcome = np.concatenate((column, column, column, independent))
        scores["source", point] = information(joint, target_outcomes, (source_outcome, 1 - source_outcome))
    for point in counts(target):
        target_outcome = study.RULES[:, point]
        scores["target", point] = information(joint, target_outcomes, (target_outcome, 1 - target_outcome))
    best = {}
    for role in study.ROLES:
        point, gain = max(((point, value) for (candidate, point), value in scores.items() if candidate == role),
                          key=lambda entry: (round(entry[1], 12), -entry[0]))
        best[role] = {"point": point, "gain": gain}
    chosen = max(study.ROLES, key=lambda role: (round(best[role]["gain"], 12), role))
    return {"before": risk(joint, target_outcomes), "best": best, "chosen": chosen,
            "gain": best[chosen]["gain"], "gainIfModeKnown": revealed_mode}


def compare(prior, row):
    source = base.evidence(row["source"])
    target_rows = [*row["targetInitial"], *(plan["execution"] for plan in row["plans"])]
    target = base.evidence(target_rows)
    return {"episode": row["episode"], "panel": row["panel"], **design(prior, source, target, row["queries"])}


def describe(rows):
    panels = defaultdict(list)
    panels["all"] = rows
    for row in rows:
        panels[row["panel"]].append(row)
    return {panel: {"policies": len(subset), "before": mean(row["before"] for row in subset),
                    "bestPerRole": {role: mean(row["best"][role]["gain"] for row in subset) for role in study.ROLES},
                    "bestBoth": mean(row["gain"] for row in subset),
                    "sourceSelections": sum(row["chosen"] == "source" for row in subset),
                    "modeKnown": mean(row["gainIfModeKnown"] for row in subset)}
            for panel, subset in panels.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with gzip.open(args.archive, "rt", encoding="utf-8") as handle:
        archived = json.load(handle)
    assert archived["run"] == study.RUN
    prior = base.distribution(base.WEIGHTS[0])
    rows = [compare(prior, row) for row in archived["rows"]]
    result = {"run": RUN, "release": archived["release"], "forecastSeal": archived["forecastSeal"],
              "summary": describe(rows), "rows": rows}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
