"""Enumerate every one-probe strategy's population bound for R685 inputs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import rtm_active_internal_memory as plan
import rtm_active_internal_trial as active
import rtm_fresh_backbone_trial as fresh
import rtm_product_revision_prospective as trial
from rtm_internal_readout import print_report
from rtm_internal_readout_oracle import oracle_probability

from rtm_model.revision_evidence import digest


def risk(case, option, group):
    gate, route, target, episode = (case[k] for k in ("gate", "route", "target", "episode"))
    prior = oracle_probability(gate, route, target, (0, 0), group, episode)
    marginal = plan.marginal(case["masses"])
    if option is None or not plan.permitted(case, case["options"][option]["point"]):
        return prior * (1 - prior), (prior - marginal) ** 2
    point = case["options"][option]["point"]
    p = oracle_probability(gate, route, point, (0, 0), group, episode)
    ideal = mismatch = mean = 0.0
    for observed, weight in enumerate((1 - p, p)):
        if weight == 0:
            continue
        q = oracle_probability(gate, route, target, (1 << point, observed << point), group, episode)
        predicted = plan.marginal(plan.distribution(case["masses"], 1 + option, observed))
        ideal += weight * q * (1 - q)
        mismatch += weight * (q - predicted) ** 2
        mean += weight * q
    assert abs(mean - prior) < 1e-12
    return ideal, mismatch


def evaluate(path):
    trial.select_fixture(active.RUN)
    archive = fresh.read(path)
    assert archive["seal"] == digest(archive["sealed"])
    policies = archive["sealed"]["policies"]
    assert archive["sealed"]["policySeal"] == digest(policies)
    panels = defaultdict(list)
    values = defaultdict(list)
    for case, picks in zip(policies["data"]["cases"], policies["decisions"], strict=True):
        group = trial.experiment.coordinates(case["episode"])[0]
        risks = [risk(case, option, group) for option in (0, 1, 2, None)]
        optimal = min(ideal for ideal, _ in risks)
        rule, mismatch = risks[picks["rule"]]
        panels[trial.experiment.PANELS[group]].append(rule + mismatch - optimal)
        values["optimal"].append(optimal)
        values["selectionGap"].append(rule - optimal)
        values["forecastGap"].append(mismatch)
        for name, index in picks.items():
            values[name].append(sum(risks[index]))
        values["none"].append(sum(risks[-1]))
    means = {key: fmean(row) for key, row in values.items()}
    ceiling = means["rule"] - means["optimal"]
    assert abs(ceiling - means["selectionGap"] - means["forecastGap"]) < 1e-12
    assert len(values["rule"]) == 1024
    return {
        "run": 687,
        "policySeal": archive["sealed"]["policySeal"],
        "cases": 1024,
        "expected": means,
        "maximumExpectedGainOverRule": ceiling,
        "canReachThreshold": ceiling >= 0.002,
        "maximumExpectedGainByPanel": {name: fmean(row) for name, row in panels.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    print_report(evaluate(parser.parse_args().data))
