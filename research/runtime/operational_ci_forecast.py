import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
from time import monotonic

import torch

from archive_triple_forecast import canonical
from learned_relation_proposals import restored
from qwen_causal_relation_memory import CAP, MODEL_ARTIFACTS, measure, mean_brier
from qwen_joint_pair import parent_record
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights
from qwen_joint_triple_readout import CALIBRATION, QUESTIONS, fit_coefficients
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


START = "2026-12-07T00:00:00Z"
CUTOFF = "2026-12-11T08:00:00Z"
TARGET_SECONDS = 480
MIN_SUPPORT = 4
FEATURES = ("pull_request", "utc_before_noon", "main_branch", "another_job_active", "more_than_100_steps")
FILE = ".github/workflows/research-contract.yml"


def as_time(value):
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())


def historical_steps(commit):
    assert re.fullmatch(r"[a-f0-9]{40}", commit)
    result = subprocess.run(["git", "show", f"{commit}:{FILE}"], text=True, capture_output=True, check=False)
    if result.returncode:
        return None
    start = re.search(r"^  pytorch-parity:\s*$", result.stdout, re.MULTILINE)
    if start is None:
        return None
    block = re.split(r"\n  [\w-]+:", result.stdout[start.end():], maxsplit=1)[0]
    return len(re.findall(r"^      - (?:name|uses|run):", block, re.MULTILINE))


def snapshot(source, *, size=120, cutoff=CUTOFF):
    runs = [json.loads(line) for line in source.read_text().splitlines()]
    assert (size is None or len(runs) == size) and len({row["id"] for row in runs}) == len(runs)
    capture = []
    saved_steps = {}
    for row in runs:
        commit = row["head_sha"]
        if commit not in saved_steps:
            saved_steps[commit] = historical_steps(commit)
        capture.append({"run": row["id"], "commit": commit, "attempt": row["run_attempt"], "created": row["created_at"],
                        "event": row["event"], "main": row["head_branch"] == "main", "steps": saved_steps[commit],
                        "jobs": [{"id": job["id"], "status": job["status"], "outcome": job["conclusion"],
                                  "start": job["started_at"], "end": job["completed_at"]} for job in row["jobs"]]})
    return {"repository": "JDeun/relational-tool-memory", "workflow": FILE, "cutoff": cutoff, "runs": capture}


def cohort(metadata, cutoff=CUTOFF):
    assert metadata["workflow"] == FILE and metadata["cutoff"] == cutoff
    dropped = Counter()
    available = [(job["id"], job["start"], job["end"]) for row in metadata["runs"] for job in row["jobs"] if job["start"]]
    cases = []
    for row in metadata["runs"]:
        if row["attempt"] != 1:
            dropped["notFirstAttempt"] += 1
            continue
        if len(row["jobs"]) != 1:
            dropped["missingOrRepeatedJob"] += 1
            continue
        job = row["jobs"][0]
        if not job["start"] or not job["end"] or not (START <= job["start"] < job["end"] <= cutoff):
            dropped["outsideTimeWindowOrMissingTime"] += 1
            continue
        if job["status"] != "completed" or job["outcome"] in (None, "cancelled", "skipped"):
            dropped["cancelledSkippedOrIncomplete"] += 1
            continue
        active = any(other != job["id"] and start < job["start"] and (end is None or job["start"] < end)
                     for other, start, end in available)
        value = row["steps"]
        bits = (int(row["event"] == "pull_request"), int(job["start"][11:13] < "12"), int(row["main"]),
                int(active), int(value > 100) if value is not None else None)
        seconds = as_time(job["end"]) - as_time(job["start"])
        cases.append({"run": row["run"], "job": job["id"], "start": job["start"], "end": job["end"],
                      "outcome": job["outcome"], "seconds": seconds, "x": bits, "y": int(seconds > TARGET_SECONDS)})
    return sorted(cases, key=lambda row: (row["start"], row["job"])), dict(dropped)


def rate(history):
    return (1 + sum(row["y"] for row in history)) / (2 + len(history))


def average_duration(history):
    return sum(row["seconds"] for row in history) / len(history)


def mean_absolute(predictions, outcomes):
    return sum(abs(p - y) for p, y in zip(predictions, outcomes, strict=True)) / len(outcomes)


def prior_rows(cases, current):
    return [row for row in cases if row["end"] <= current["start"] and row["job"] != current["job"]]


def supported(history, sample, columns):
    match = tuple(sample["x"][index] for index in columns)
    if None in match:
        return []
    return [row for row in history if tuple(row["x"][index] for index in columns) == match]


def forecasts(metadata, head, duration=False):
    cases, dropped = cohort(metadata)
    split = 3 * len(cases) // 5
    development, held = cases[:split], cases[split:]
    assert development and held
    evaluation = development[len(development) // 2:]
    estimate = average_duration if duration else rate
    metric = mean_absolute if duration else mean_brier
    target = "seconds" if duration else "y"

    def development_error(columns):
        values = []
        for row in evaluation:
            history = prior_rows(development, row)
            match = supported(history, row, columns)
            supported_row = len(match) >= MIN_SUPPORT
            estimate_at_start = estimate(match if supported_row else history)
            if duration and supported_row and len(columns) == 2:
                estimate_at_start = min(900, max(300, estimate_at_start))
            values.append(estimate_at_start)
        return metric(values, [row[target] for row in evaluation])

    single = min(range(len(FEATURES)), key=lambda field: development_error((field,)))
    shortlist_at = evaluation[0] if duration else held[0]
    training = [(row["x"], row["y"]) for row in prior_rows(development, shortlist_at) if None not in row["x"]]
    assert training
    ranked = head.rank(training)
    op, pair = min(ranked[:6], key=lambda rule: development_error(rule[1])) if duration else ranked[0]
    result = []
    for row in held:
        history = prior_rows(cases, row)
        marginal = estimate(history)
        best_single = supported(history, row, (single,))
        raw = supported(history, row, pair)
        point = None
        if len(raw) >= MIN_SUPPORT:
            left, right = (row["x"][index] for index in pair)
            value = estimate(raw)
            if duration:
                value = (min(900, max(300, value)) - 300) / 600
            point = (left, right, 0.125 + 0.75 * value)
        direct = marginal
        if point is not None:
            direct = decode_duration(point[2]) if duration else point[2]
        result.append({**row, "availableHistory": len(history), "pairedSupport": len(raw), "point": point,
                       "marginal": marginal, "single": estimate(best_single) if len(best_single) >= MIN_SUPPORT else marginal,
                       "direct": direct})
        if duration:
            result[-1]["recent"] = average_duration(sorted(history, key=lambda item: (item["end"], item["job"]))[-12:])
    outcome = Counter(row["outcome"] for row in cases)
    return result, {"included": len(cases), "development": split, "outcomes": dict(outcome), "excluded": dropped,
                    "secondsRange": [min(row["seconds"] for row in cases), max(row["seconds"] for row in cases)],
                    "missingWorkflow": sum(row["x"][-1] is None for row in cases), "learnedFeatures": [FEATURES[i] for i in pair],
                    "candidateOperation": op, "singleFeature": FEATURES[single], "trainingBefore": shortlist_at["start"],
                    "developmentRowsEligibleForCandidateSelection": len(training)}


def decode_duration(probability):
    return 300 + 800 * (min(0.875, max(0.125, probability)) - 0.125)


def score(record, held, metadata, calibration, duration=False):
    target = [row["seconds" if duration else "y"] for row in held]
    metric = mean_absolute if duration else mean_brier
    name = "maeSeconds" if duration else "brier"
    keys = ("marginal", "single", "direct", "recent") if duration else ("marginal", "single", "direct")
    comparisons = {key: metric([row[key] for row in held], target) for key in keys}
    direct = comparisons["direct"]
    best_simple = min(value for key, value in comparisons.items() if key != "direct")
    support = [index for index, row in enumerate(held) if row["point"] is not None]
    evaluations = []
    for question, model, frozen in zip(QUESTIONS, record["reports"], calibration, strict=True):
        _, anchors, slopes = fit_coefficients({"oddsByLeft": frozen["calibration"]}, CALIBRATION)
        lookup = {(a, b, p): probability(odds, anchors[a][b], slopes[a][b]) for a, b, p, odds in model["phases"]["held"]}
        if duration:
            lookup = {point: decode_duration(p) for point, p in lookup.items()}
        estimates = [lookup[row["point"]] if row["point"] is not None else row["marginal"] for row in held]
        quality = metric(estimates, target)
        selected = metric([estimates[i] for i in support], [target[i] for i in support]) if support else None
        evaluations.append({"question": question, name: quality, "supportedMaeSeconds" if duration else "supportedBrier": selected,
                            "gainVsSimple": best_simple - quality, "gapVsDirect": quality - direct,
                            "predictions": estimates})
    late = sum(row["y"] for row in held)
    adequate = len(held) >= 24 and (duration or (late >= 6 and len(held) - late >= 6))
    gain, gap = (10, 5) if duration else (0.01, 0.005)
    keep = adequate and all(row["gainVsSimple"] >= gain and row["gapVsDirect"] <= gap for row in evaluations)
    return {**metadata, "held": len(held), "overTarget": late, "atOrBelowTarget": len(target) - late,
            "supported": len(support), "abstainedWithFallback": len(held) - len(support), "baselines": comparisons,
            "evaluations": evaluations, "adequate": adequate, "keep": keep, "forecasts": held}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--snapshot", type=Path)
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--verify", type=Path)
    parser.add_argument("--duration", action="store_true")
    args = parser.parse_args()
    if args.snapshot:
        print(canonical(snapshot(args.snapshot)).decode())
        return
    started = monotonic()
    signal.alarm(CAP)
    torch.set_num_threads(1)
    run = "190" if args.duration else "188"
    source = (RESULTS / f"rtm-autoresearch-{run}-inputs.json").read_bytes()
    if args.duration:
        primary = json.loads((RESULTS / "rtm-autoresearch-188-inputs.json").read_bytes())
        assert {row["run"] for row in primary["runs"]}.isdisjoint(row["run"] for row in json.loads(source)["runs"])
    proposal = (RESULTS / "rtm-autoresearch-182.json").read_bytes()
    frozen = (RESULTS / "rtm-autoresearch-183.json").read_bytes()
    parent, _, parent_digest = parent_record(sha256(sys.stdin.buffer.read()).hexdigest())
    weights = parent["stages"][1]["data"]["weights"]
    reference = json.loads(frozen)
    assert reference["scores"]["keep"] and reference["weightsDigest"] == weights["sha256"]
    identity = {"run": run, "snapshotDigest": sha256(source).hexdigest(), "proposalDigest": sha256(proposal).hexdigest(),
                "calibrationDigest": sha256(frozen).hexdigest(), "parentDigest": parent_digest, "weightsDigest": weights["sha256"]}
    held, metadata = forecasts(json.loads(source), restored(json.loads(proposal)["weights"]["learned"]), args.duration)
    points = {"held": sorted({row["point"] for row in held if row["point"] is not None})}
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        record = {**identity, **measure(args.checkpoint, load_weights(MODEL_ARTIFACTS, weights), points),
                  "wallSeconds": monotonic() - started}
    assert all(record[key] == reference[key] for key in ("model", "revision", "files", "precision"))
    assert all(record[key] == value for key, value in identity.items()) and 0 < record["seconds"] <= record["wallSeconds"] <= CAP
    assert all([tuple(row[:3]) for row in report["phases"]["held"]] == points["held"] for report in record["reports"])
    scores = score(record, held, metadata, reference["reports"], args.duration)
    if args.verify:
        verify_or_print(json.loads(canonical({**record, "scores": scores})), args.verify)
    else:
        print(canonical({**record, "scores": scores}).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
