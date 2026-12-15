"""Fit a fixed rule/memory blend from earlier completed tool executions."""

import argparse
import json
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

import torch
from rtm_discovered_learned_memory import policy_source
from rtm_joint_policy_transfer import JointEvents, JointPairs
from rtm_policy_transfer_audit import verified_rows
from rtm_sparse_policy_transfer import (
    DEVELOPMENT,
    HELD_PER_GROUP,
    RuleControls,
    actual,
    decode,
    prepare,
    restore_training,
    world,
)

from rtm_model.qwen import PersistentRTM

OBSERVATION_COUNTS = ("anchor", "probe")


def case_groups(requests):
    remaining = Counter(tool for tool, _ in requests)
    assert set(remaining.values()) <= {2, 3}
    return ["anchor" if remaining[tool] == 3 else "probe" for tool, _ in requests]


def weight(predictions, differences, labels):
    numerator = sum((label - prediction) * difference for prediction, difference, label in
                    zip(predictions, differences, labels, strict=True))
    denominator = sum(difference ** 2 for difference in differences)
    return min(1., max(0., numerator / denominator)) if denominator else 0.


def fit_calibration(report):
    assert report["run"] == 468
    observations = {group: [] for group in OBSERVATION_COUNTS}
    for row in verified_rows(report):
        estimates = row["probabilities"]
        for group, reference, memory, label in zip(case_groups(row["inputs"]), estimates["factored_rule"], estimates["pairs"],
                                                   row["labels"], strict=True):
            observations[group].append((reference, memory, label))
    calibrated = {}
    for group, cases in observations.items():
        reference, memory, labels = zip(*cases, strict=True)
        center = (.5,) * len(cases)
        shrinkage = weight(center, [rule - .5 for rule in reference], labels)
        adjusted = [.5 + shrinkage * (rule - .5) for rule in reference]
        memory_weight = weight(adjusted, [p - rule for p, rule in zip(memory, adjusted, strict=True)], labels)
        calibrated[group] = {"directScale": shrinkage, "memoryWeight": memory_weight, "calibrationRequests": len(labels)}
    return {"run": 470, "sourceForecastCommitment": report["forecastCommitment"], "trainingCommit": report["releaseCommit"],
            "calibration": calibrated, "hasLearnedContribution": any(row["memoryWeight"] for row in calibrated.values())}


def forecast(row, calibration):
    groups = case_groups(row["inputs"])
    estimates = row["probabilities"]
    adjusted = [.5 + calibration[group]["directScale"] * (rule - .5)
                for group, rule in zip(groups, estimates["factored_rule"], strict=True)]
    combined = [rule + calibration[group]["memoryWeight"] * (model - rule)
                for group, rule, model in zip(groups, adjusted, estimates["pairs"], strict=True)]
    estimates.update(adjusted_rule=adjusted, blended=combined)


def summarize(rows):
    arms = ("factored_rule", "adjusted_rule", "blended", "pairs")
    scores = {}
    for name in ("all", "stable", "shifted", *OBSERVATION_COUNTS):
        losses = {arm: [] for arm in arms}
        for row in rows:
            if name in ("stable", "shifted") and row["group"] != name:
                continue
            groups = case_groups(row["inputs"])
            for arm in arms:
                terms = [(p - label) ** 2 for group, p, label in zip(groups, row["probabilities"][arm], row["labels"], strict=True)
                         if name not in OBSERVATION_COUNTS or group == name]
                if terms:
                    losses[arm].append(mean(terms))
        scores[name] = {arm: mean(losses[arm]) for arm in arms}
    total = scores["all"]
    gain = min(total["factored_rule"], total["adjusted_rule"]) - total["blended"]
    worst = max(scores[group]["blended"] - min(scores[group]["factored_rule"], scores[group]["adjusted_rule"])
                for group in ("stable", "shifted", *OBSERVATION_COUNTS))
    return {"scores": scores, "gain": gain, "worstGroupRegression": worst, "accepted": gain >= .01 and worst <= .015}


def prospective(args, frozen):
    torch.set_num_threads(4)
    checked, _ = restore_training(args.trained, frozen["trainingCommit"], (JointPairs, JointEvents))
    arms = {"pairs": checked["pairs"]}
    rule = RuleControls([world("development", index) for index in range(DEVELOPMENT)])
    reader = PersistentRTM.load(args.checkpoint, args.weights, scope="calibrated-transfer-470", warmup=False)
    with closing(policy_source()) as db:
        prepared = [prepare(db, arms, rule, index, shifted=shifted, split="calibrated-physical")
                    for shifted, index in product((False, True), range(HELD_PER_GROUP))]
        decode(reader, prepared, arms)
        rows = [row for row, _, _ in prepared]
        for row in rows:
            forecast(row, frozen["calibration"])
        commitment = sha256(json.dumps([frozen, rows], sort_keys=True).encode()).hexdigest()
        for row, _, policies in prepared:
            row["labels"] = [actual(db, policies, tool, cell, 1, f"calibrated-{row['group']}-{row['world']}-{tool}-{cell}")
                             for tool, cell in row["inputs"]]
    return {**frozen, "forecastCommitment": commitment, "heldRequests": sum(len(row["labels"]) for row in rows),
            "rows": rows, **summarize(rows)}


def verify(frozen, report):
    assert frozen["run"] == report["run"] == 470
    assert all(report[name] == value for name, value in frozen.items())
    rows = report["rows"]
    assert len({(row["group"], row["world"]) for row in rows}) == len(rows) == 2 * HELD_PER_GROUP
    prospective = []
    for row in rows:
        expected = {key: value for key, value in row.items() if key != "labels"}
        expected["probabilities"] = row["probabilities"].copy()
        forecast(expected, frozen["calibration"])
        assert expected["probabilities"] == row["probabilities"]
        assert all(type(label) is int and label in (0, 1) for label in row["labels"])
        assert len(row["inputs"]) == len(row["labels"])
        prospective.append(expected)
    assert sum(len(row["labels"]) for row in rows) == report["heldRequests"]
    commitment = sha256(json.dumps([frozen, prospective], sort_keys=True).encode()).hexdigest()
    assert commitment == report["forecastCommitment"]
    scores = summarize(rows)
    assert all(report[key] == value for key, value in scores.items())
    gain_upper = mean(mean(max(rule ** 2 - blend ** 2, (1 - rule) ** 2 - (1 - blend) ** 2)
                           for rule, blend in zip(row["probabilities"]["adjusted_rule"],
                                                  row["probabilities"]["blended"], strict=True)) for row in prospective)
    return {"forecastCommitmentVerified": True, "heldRequests": report["heldRequests"],
            "forecastOnlyGainUpperBound": gain_upper, **scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--fit", type=Path)
    inputs.add_argument("--evaluate", type=Path)
    inputs.add_argument("--verify", type=Path, nargs=2, metavar=("CALIBRATION", "RESULT"))
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--release-commit")
    args = parser.parse_args()
    if args.fit:
        result = fit_calibration(json.loads(args.fit.read_text()))
    elif args.verify:
        result = verify(*(json.loads(path.read_text()) for path in args.verify))
    else:
        if None in (args.trained, args.checkpoint, args.weights, args.release_commit):
            parser.error("Evaluation requires the fitted weights, frozen Qwen checkpoint and code commit.")
        frozen = json.loads(args.evaluate.read_text())
        assert frozen["run"] == 470 and frozen["hasLearnedContribution"]
        result = {**prospective(args, frozen), "releaseCommit": args.release_commit}
    print(json.dumps(result, indent=2, sort_keys=True))
