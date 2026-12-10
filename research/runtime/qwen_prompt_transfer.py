import argparse
from functools import partial
from itertools import combinations, groupby
import json
from math import fsum, log
from pathlib import Path
from statistics import mean

import torch

from directional_reliability import failure_probability, joint_table
from qwen_bridge import fit_affine
from qwen_channel_interaction import PROMPT, calibrated
from qwen_directional import (
    ARM_NAMES, EVAL_EPISODES, HELD_RATES, HOLDOUT, TRAIN_EPISODES, TRAIN_RATES,
    cohort, measure, timing_summary, validate_run,
)
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/two-mode/135"
QUESTIONS = ("Do you expect the decoder to fail? Answer:", "Will this decoding attempt end in failure? Answer:")
PROFILES = (("one", (1, 6, 3, 5, 2)), ("two", (7, 2, 2, 5, 3)))
SENTINEL = "csv-left-134"


def direct_probabilities(estimates):
    joint, _ = joint_table(estimates)
    return [float(p) for p in failure_probability(joint)]


def positive_affine(inputs, targets):
    assert len(inputs) == len(targets) == 48
    a, b = mean(inputs), mean(targets)
    covariance = fsum((x - a) * (y - b) for x, y in zip(inputs, targets, strict=True))
    variance = fsum((x - a) ** 2 for x in inputs)
    scale = max(covariance / variance, 1e-6) if variance else 1e-6
    return {"scale": scale, "bias": b - scale * a}


def align_posterior(anchors, *, targets):
    return {question: positive_affine(odds, targets) for question, odds in anchors.items()}


def transported_calibrations(report, question, training):
    anchors = report["anchorOdds"]
    raw, canonical = anchors[question], anchors[PROMPT]
    existing = report["calibration"]
    alignment = positive_affine(raw, canonical)
    transported = {"scale": existing["scale"] * alignment["scale"],
                   "bias": existing["scale"] * alignment["bias"] + existing["bias"]}
    observed_odds, labels = [], []
    for i, case in enumerate(training):
        patterns, _, _, y = case["rows"]["calibration"].T
        observed_odds.extend(raw[16 * i + j] for j in patterns.tolist())
        labels.extend(y.tolist())
    return {"unadjusted": existing, "canonicalAligned": transported,
            "labelledPerQuestion": fit_affine(observed_odds, labels),
            "posteriorAligned": report["posteriorCalibration"][question]}


def monotone_diagnostic(odds, joint):
    # Pool adjacent groups whose posterior means violate the order of the log odds.
    posterior = failure_probability(joint)
    groups = []
    for _, group in groupby(sorted(range(len(odds)), key=odds.__getitem__), key=odds.__getitem__):
        indices = list(group)
        groups.append((sum(sum(joint[i]) for i in indices), sum(joint[i][1] for i in indices), indices))
        while len(groups) > 1:
            a, b, left = groups[-2]
            c, d, right = groups[-1]
            if b * c <= d * a:
                break
            groups[-2:] = [(a + c, b + d, left + right)]
    floor = sum(2 * sum(joint[i]) * (posterior[i] - mass / weight) ** 2
                for weight, mass, indices in groups for i in indices)
    inversions = sum((odds[i] - odds[j]) * float(posterior[i] - posterior[j]) < 0
                     for i, j in combinations(range(len(odds)), 2))
    return {"expectedExcessBrierFloor": float(floor), "inversions": inversions}


def verify_134_reference(reports, arms):
    previous = json.loads((Path(__file__).resolve().parents[1] / "results/rtm-autoresearch-134.json").read_text())
    check = {}
    for arm in arms:
        check[arm] = max(abs(x - y) for x, y in zip(
            reports[arm]["readouts"][SENTINEL][HOLDOUT]["initial"],
            previous["reports"][arm]["readouts"]["csv-left"][HOLDOUT]["initial"], strict=True))
    assert max(check.values()) <= 1e-5
    return check


def score(training, evaluation, record, targets):
    validate_run(record)
    check = verify_134_reference(record["reports"], ARM_NAMES)
    for report in record["reports"].values():
        replayed = align_posterior(report["anchorOdds"], targets=targets)
        assert report["posteriorCalibration"] == replayed
    candidate = record["reports"]["directional"]
    text = record["reports"]["text"]
    legacy = record["reports"]["legacy"]
    maps = {question: transported_calibrations(candidate, question, training) for question in QUESTIONS}
    scores = []
    for i, (key, case) in enumerate(evaluation.items()):
        clean, dirty, reread, labels = case["rows"]["evaluation"].T
        joint, _ = joint_table(case["rates"])
        direct = torch.tensor([float(p) for p in failure_probability(joint)], dtype=torch.float64)[clean]
        for j, question in enumerate(QUESTIONS):
            raw = candidate["readouts"][key][question]
            mapping = maps[question]
            selected = mapping["posteriorAligned"]
            initial, stale, restored = (calibrated(raw[field], selected)[:, 1]
                                         for field in ("initial", "stale", "restored"))
            text_raw = text["readouts"][key][question]["initial"]
            legacy_raw = legacy["readouts"][key][question]["initial"]
            predictions = {name: calibrated(raw["initial"], fit)[:, 1][clean] for name, fit in mapping.items()}
            predictions.update({
                "direct": direct,
                "text": calibrated(text_raw, text["posteriorCalibration"][question])[:, 1][clean],
                "legacy": calibrated(legacy_raw, legacy["calibration"])[:, 1][clean],
            })
            brier_loss = {name: 2 * (values - labels).square() for name, values in predictions.items()}
            model_loss = brier_loss["posteriorAligned"]
            gain = brier_loss["unadjusted"] - model_loss
            draws = torch.randint(EVAL_EPISODES, (2000, EVAL_EPISODES),
                                  generator=torch.Generator().manual_seed(13511 + 2 * i + j))
            lower = gain[draws].mean(dim=1).kthvalue(100).values.item()
            upper = {arm: (model_loss - brier_loss[arm])[draws].mean(dim=1).kthvalue(1900).values.item()
                     for arm in ("direct", "text")}
            accuracy = {name: ((values > 0.5) == labels).double().mean().item()
                        for name, values in predictions.items()}
            replay = {"reboundError": (initial[clean] - restored[clean]).abs().max().item(),
                      "rereadError": (initial[clean] - restored[reread]).abs().max().item(),
                      "wrongBindingBrier": (2 * (stale[clean] - labels).square()).mean().item(),
                      "wrongRecordBrier": (2 * (initial[dirty] - labels).square()).mean().item()}
            point_gain = gain.mean().item()
            keep = (point_gain >= 0.01 and lower > 0 and max(upper.values()) <= 0.02
                    and accuracy["direct"] - accuracy["posteriorAligned"] <= 0.03
                    and max(replay["reboundError"], replay["rereadError"]) <= 1e-6)
            scores.append({"cohort": key, "question": question, "gain": point_gain, "lower95": lower,
                           "upper95": upper, "brier": {name: losses.mean().item() for name, losses in brier_loss.items()},
                           "accuracy": accuracy, "replay": replay,
                           "postHocMonotone": monotone_diagnostic(raw["initial"], joint), "keep": keep})
    timing = timing_summary(record["timing"])
    quality = all(row["keep"] for row in scores)
    cost = timing["pairedLatencyGain"] >= 0.20 and timing["tokenGain"] >= 0.25
    return {"sentinelMaxLogOddsError": check, "directionalCalibrations": maps,
            "rows": scores, **timing, "passesQuality": quality, "passesCost": cost, "keep": quality and cost}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    training = [cohort("compression", name, rates, {"train": TRAIN_EPISODES, "calibration": TRAIN_EPISODES})
                for name, rates in TRAIN_RATES]
    evaluation = {f"{tool}-{name}": cohort(tool, name, rates, {"evaluation": EVAL_EPISODES}, domain=DOMAIN)
                  for tool in ("compression", "csv") for name, rates in PROFILES}
    sentinel = cohort("csv", HELD_RATES[0][0], HELD_RATES[0][1], {})
    identities = [case["identity"] for case in (*training, *evaluation.values(), sentinel)]
    calls = sum(x["probeCalls"] + sum(y["calls"] for y in x["data"].values()) for x in identities)
    assert calls == 39136
    data = {"run": "135", "decoderCalls": calls, "cohorts": identities}
    probabilities = [p for case in training for p in direct_probabilities(case["rates"])]
    targets = [log(p / (1 - p)) for p in probabilities]
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(args.checkpoint, training, {**evaluation, SENTINEL: sentinel},
                                    questions=(PROMPT, *QUESTIONS, HOLDOUT),
                                    timing_case=("csv-one", QUESTIONS[0], 13521),
                                    aligner=partial(align_posterior, targets=targets))}
    assert tuple(record["reports"]) == ARM_NAMES
    verify_or_print({**record, "scores": score(training, evaluation, record, targets)}, args.verify)


if __name__ == "__main__":
    main()
