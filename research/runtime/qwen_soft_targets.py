import argparse
from functools import partial
from hashlib import sha256
import json
from math import log
from pathlib import Path

import torch

from directional_reliability import failure_probability, joint_table
from qwen_channel_interaction import PROMPT, calibrated
from qwen_directional import (
    EVAL_EPISODES, HELD_RATES, HOLDOUT, TEACHER_ARMS, TRAIN_EPISODES, TRAIN_RATES,
    cohort, measure, timing_summary, validate_run,
)
from qwen_prompt_transfer import SENTINEL, align_posterior, monotone_diagnostic, verify_134_reference
from two_mode_factorized import verify_or_print


DOMAIN = "rtm/two-mode/136"
QUESTIONS = ("Will this decoder run fail? Answer:", "Do you predict a decoding failure? Answer:")
PROFILES = (("one", (1, 5, 2, 7, 2)), ("two", (6, 2, 6, 1, 3)))


def teacher_data(training):
    tables = [failure_probability(joint_table(case["rates"])[0]) for case in training]
    chosen = [torch.tensor([float(p) for p in table])[case["rows"]["train"][:, 0]]
              for table, case in zip(tables, training, strict=True)]
    p = torch.stack(chosen, dim=1).flatten()
    targets = torch.stack((1 - p, p), dim=1)
    anchor_logits = [log(float(p / (1 - p))) for table in tables for p in table]
    return targets, anchor_logits


def score(evaluation, record, anchor_logits):
    validate_run(record)
    reference = verify_134_reference(record["reports"], ("directional", "text"))
    for report in record["reports"].values():
        assert report["posteriorCalibration"] == align_posterior(report["anchorOdds"], targets=anchor_logits)

    rows = []
    for i, (key, case) in enumerate(evaluation.items()):
        clean, dirty, reread, labels = case["rows"]["evaluation"].T
        joint, _ = joint_table(case["rates"])
        direct = torch.tensor([float(p) for p in failure_probability(joint)], dtype=torch.float64)[clean]
        for j, question in enumerate(QUESTIONS):
            forecasts = {"direct": direct}
            replay, ordering = {}, {}
            for arm, report in record["reports"].items():
                raw = report["readouts"][key][question]
                mapping = report["posteriorCalibration"][question]
                initial, stale, restored = (calibrated(raw[k], mapping)[:, 1] for k in ("initial", "stale", "restored"))
                forecasts[arm] = initial[clean]
                if arm in ("directional", "softDirectional"):
                    ordering[arm] = monotone_diagnostic(raw["initial"], joint)
                    replay[arm] = {"reboundError": (initial[clean] - restored[clean]).abs().max().item(),
                                   "rereadError": (initial[clean] - restored[reread]).abs().max().item(),
                                   "wrongBindingBrier": (2 * (stale[clean] - labels).square()).mean().item(),
                                   "wrongRecordBrier": (2 * (initial[dirty] - labels).square()).mean().item()}

            loss = {arm: 2 * (p - labels).square() for arm, p in forecasts.items()}
            accuracy = {arm: ((p > 0.5) == labels).double().mean().item() for arm, p in forecasts.items()}
            candidate = loss["softDirectional"]
            gain = loss["directional"] - candidate
            draws = torch.randint(EVAL_EPISODES, (2000, EVAL_EPISODES),
                                  generator=torch.Generator().manual_seed(13611 + 2 * i + j))
            lower = gain[draws].mean(dim=1).kthvalue(100).values.item()
            upper = {name: (candidate - loss[name])[draws].mean(dim=1).kthvalue(1900).values.item()
                     for name in ("direct", "softText")}
            restored = replay["softDirectional"]
            keep = (gain.mean().item() >= 0.01 and lower > 0 and max(upper.values()) <= 0.02
                    and accuracy["direct"] - accuracy["softDirectional"] <= 0.03
                    and max(restored["reboundError"], restored["rereadError"]) <= 1e-6)
            rows.append({"cohort": key, "question": question, "gain": gain.mean().item(), "lower95": lower,
                         "upper95": upper, "brier": {name: value.mean().item() for name, value in loss.items()},
                         "accuracy": accuracy, "replay": replay, "ordering": ordering, "keep": keep})

    timing = timing_summary(record["timing"], ("softDirectional", "softText"))
    quality = all(row["keep"] for row in rows)
    cost = timing["pairedLatencyGain"] >= 0.20 and timing["tokenGain"] >= 0.25
    return {"sentinelMaxLogOddsError": reference, "rows": rows, **timing,
            "passesQuality": quality, "passesCost": cost, "keep": quality and cost}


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
    soft_targets, anchor_logits = teacher_data(training)
    data = {"run": "136", "decoderCalls": calls, "cohorts": identities,
            "teacherTargetsDigest": sha256(json.dumps(soft_targets.tolist()).encode()).hexdigest()}
    if args.verify:
        record = json.loads(args.verify.read_text())
        assert all(record[key] == value for key, value in data.items())
    else:
        record = {**data, **measure(args.checkpoint, training, {**evaluation, SENTINEL: sentinel},
                                    questions=(PROMPT, *QUESTIONS, HOLDOUT),
                                    timing_case=("csv-one", QUESTIONS[0], 13621),
                                    aligner=partial(align_posterior, targets=anchor_logits),
                                    soft_targets=soft_targets)}
    assert tuple(record["reports"]) == TEACHER_ARMS
    verify_or_print({**record, "scores": score(evaluation, record, anchor_logits)}, args.verify)


if __name__ == "__main__":
    main()
