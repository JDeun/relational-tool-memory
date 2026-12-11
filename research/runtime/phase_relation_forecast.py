import argparse
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
from time import monotonic

import torch

from archive_triple_forecast import canonical
from operational_ci_forecast import (
    CAP, CUTOFF, FILE, MIN_SUPPORT, MODEL_ARTIFACTS, as_time, average_duration, cohort, mean_absolute, prior_rows, snapshot, supported,
)
from qwen_causal_relation_memory import measure
from qwen_joint_pair import parent_record
from qwen_joint_pair_cue import frozen_readout
from qwen_joint_pair_dispatch import probability
from qwen_joint_pair_receipts import load_weights
from qwen_joint_triple_readout import CALIBRATION, CONTEXTS, QUESTIONS, addressed, fit_coefficients
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


ANCHORS = tuple(range(300, 901, 50))
CONDITIONS = ((), (0,), (3,), (0, 3))
OPTIONS = tuple(product(CONDITIONS, (12, 24, None)))


def workflow_plan(commit):
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    result = subprocess.run(["git", "show", f"{commit}:{FILE}"], text=True, capture_output=True)
    if result.returncode:
        return []
    header = re.search(r"^  pytorch-parity:\s*$", result.stdout, re.MULTILINE)
    if header is None:
        return []
    block = re.split(r"\n  [\w-]+:", result.stdout[header.end():], maxsplit=1)[0]
    plan = []
    for kind, label in re.findall(r"^      - (name|uses|run):\s*([^\n]+)", block, re.MULTILINE):
        label = label.strip().strip('"\'')
        plan.append(label if kind == "name" else f"Run {label}")
    return plan


def capture(source, *, size=120, cutoff=CUTOFF):
    short = snapshot(source, size=size, cutoff=cutoff)
    runs = [json.loads(line) for line in source.read_text().splitlines()]
    short["plans"], short["timings"] = {}, {}
    for row in runs:
        commit = row["head_sha"]
        if commit not in short["plans"]:
            short["plans"][commit] = workflow_plan(commit)
        for job in row["jobs"]:
            timings = short["timings"][str(job["id"])] = []
            for step in job["steps"]:
                start, end = step["started_at"], step["completed_at"]
                if start and end and step["conclusion"] == "success" and start <= end:
                    timings.append((step["name"], as_time(end) - as_time(start)))
    return short


def time_cases(source):
    rows, excluded = cohort(source, source["cutoff"])
    metadata = {row["run"]: row for row in source["runs"]}
    for row in rows:
        plan = source["plans"][metadata[row["run"]]["commit"]]
        assert len(plan) == metadata[row["run"]]["steps"] or not plan
        executed = defaultdict(int)
        for label, duration in source["timings"][str(row["job"])]:
            if label in plan:
                executed[label] += duration
        row.update(plan=list(dict.fromkeys(plan)), actualPhases=dict(executed), setup=row["seconds"] - sum(executed.values()))
    return rows, excluded


def ordered(history):
    return sorted(history, key=lambda row: (row["end"], row["job"]))


def plan_line(history, planned_count):
    points = [(len(row["plan"]), row["seconds"]) for row in history if row["plan"]]
    slopes = [(stop - start) / (right - left) for index, (left, start) in enumerate(points)
              for right, stop in points[index + 1:] if abs(right - left) >= 3]
    if len(slopes) < MIN_SUPPORT or not planned_count:
        return average_duration(history), 0.0
    per_step = min(20, max(0, median(slopes)))
    return median(seconds - n * per_step for n, seconds in points) + planned_count * per_step, per_step


def phase_estimate(history, current, option):
    fields, span = option
    recent = ordered(history)[-span:] if span else history
    matched = supported(recent, current, fields)
    linear, gradient = plan_line(history, len(current["plan"]))
    if not current["plan"] or len(recent) < MIN_SUPPORT:
        return linear, 0
    available = defaultdict(list)
    contextual = defaultdict(list)
    for rows, index in ((recent, available), (matched, contextual)):
        for row in rows:
            for label, duration in row["actualPhases"].items():
                index[label].append(duration)
    observed, projected = 0, 0.0
    for label in current["plan"]:
        durations = contextual[label] if len(contextual[label]) >= MIN_SUPPORT else available[label]
        if len(durations) >= MIN_SUPPORT:
            projected += median(durations)
            observed += 1
        else:
            projected += gradient
    if not observed:
        return linear, 0
    overhead = matched if len(matched) >= MIN_SUPPORT else recent
    return projected + median(row["setup"] for row in overhead), observed


def encode_time(seconds):
    return 0.125 + (min(900, max(300, seconds)) - 300) / 800


def forecasts(source):
    cases, excluded = time_cases(source)
    split = 3 * len(cases) // 5
    development, holdout = cases[:split], cases[split:]
    validation = development[len(development) // 2:]

    def validation_error(predict):
        values = [predict(prior_rows(development, row), row) for row in validation]
        return mean_absolute(values, [row["seconds"] for row in validation])

    def single(history, row, field):
        previous = supported(history, row, (field,))
        return average_duration(previous if len(previous) >= MIN_SUPPORT else history)

    chosen_single = min(range(5), key=lambda field: validation_error(lambda history, row: single(history, row, field)))
    selected = min(OPTIONS, key=lambda option: validation_error(lambda history, row: phase_estimate(history, row, option)[0]))
    ledger = []
    for row in holdout:
        history = prior_rows(cases, row)
        point = tuple(row["x"][slot] for slot in (0, 3))
        estimate, support = phase_estimate(history, row, selected)
        bounded = min(900, max(300, estimate))
        ledger.append({"run": row["run"], "seconds": row["seconds"], "past": len(history), "totalPhases": len(row["plan"]),
                       "supportedPhases": support, "point": (*point, encode_time(estimate)), "phaseDirect": bounded,
                       "linear": plan_line(history, len(row["plan"]))[0], "mean": average_duration(history),
                       "recent": average_duration(ordered(history)[-12:]), "single": single(history, row, chosen_single)})
    return ledger, {"selected": selected, "single": chosen_single, "included": len(cases), "development": split,
                    "excluded": excluded, "held": len(holdout)}


def interpolate(seconds, odds, raw):
    assert all(begin < end for begin, end in zip(odds, odds[1:]))
    index = bisect_left(odds, raw)
    if index == 0 or index == len(odds):
        return seconds[0 if index == 0 else -1]
    fraction = (raw - odds[index - 1]) / (odds[index] - odds[index - 1])
    return seconds[index - 1] + fraction * (seconds[index] - seconds[index - 1])


def measure_with_anchors(checkpoint, weights, points, reference):
    def evaluate(read, _started):
        reports = []
        for question, saved in zip(QUESTIONS, reference["reports"], strict=True):
            held = []
            for a in (0, 1):
                addresses = [(b, p) for left, b, p in points if left == a]
                if addresses:
                    odds = read([addressed(b, p) for b, p in addresses], question.replace("{a}", str(a)))
                    held.extend((a, b, p, value) for (b, p), value in zip(addresses, odds, strict=True))
            reports.append({"calibration": saved["calibration"], "phases": {"anchors": saved["phases"]["anchors"], "held": held}})
        return reports

    return frozen_readout(checkpoint, weights, torch.device("cpu"), CAP, evaluate)


def score(record, ledger, metadata, old_reports):
    outcomes = [row["seconds"] for row in ledger]
    controls = {key: mean_absolute([row[key] for row in ledger], outcomes)
                for key in ("phaseDirect", "linear", "mean", "recent", "single")}
    simple = min(controls[key] for key in ("mean", "recent", "single"))
    reports = []
    for question, measured, old in zip(QUESTIONS, record["reports"], old_reports, strict=True):
        anchors = defaultdict(list)
        for a, b, _, od in measured["phases"]["anchors"]:
            anchors[a, b].append(od)
        held = {(a, b, p): od for a, b, p, od in measured["phases"]["held"]}
        _, centers, slopes = fit_coefficients({"oddsByLeft": old["calibration"]}, CALIBRATION)
        new, previous = [], []
        for row in ledger:
            a, b, p = row["point"]
            od = held[a, b, p]
            new.append(interpolate(ANCHORS, anchors[a, b], od))
            q = probability(od, centers[a][b], slopes[a][b])
            previous.append(300 + 800 * (min(0.875, max(0.125, q)) - 0.125))
        mae = mean_absolute(new, outcomes)
        reports.append({"question": question, "mae": mae, "previousMae": mean_absolute(previous, outcomes),
                        "gainVsSimple": simple - mae, "gapVsDirect": mae - controls["phaseDirect"], "values": new})
    return {**metadata, "controls": controls, "reports": reports, "ledger": ledger,
            "keep": len(ledger) >= 24 and all(row["gainVsSimple"] >= 10 and row["gapVsDirect"] <= 5 for row in reports)}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--snapshot", type=Path)
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.snapshot:
        print(canonical(capture(args.snapshot)).decode())
        return
    started = monotonic()
    signal.alarm(CAP)
    torch.set_num_threads(1)
    source = (RESULTS / "rtm-autoresearch-191-inputs.json").read_bytes()
    loaded = json.loads(source)
    for previous in (188, 190):
        older = json.loads((RESULTS / f"rtm-autoresearch-{previous}-inputs.json").read_bytes())
        assert {row["run"] for row in loaded["runs"]}.isdisjoint(row["run"] for row in older["runs"])
    frozen = (RESULTS / "rtm-autoresearch-183.json").read_bytes()
    old = json.loads(frozen)
    parent, _, parent_digest = parent_record(sha256(sys.stdin.buffer.read()).hexdigest())
    artifact = parent["stages"][1]["data"]["weights"]
    assert old["weightsDigest"] == artifact["sha256"] and old["scores"]["keep"]
    identity = {"run": "191", "sourceDigest": sha256(source).hexdigest(), "parentDigest": parent_digest,
                "weightsDigest": artifact["sha256"], "oldCalibration": sha256(frozen).hexdigest()}
    ledger, metadata = forecasts(loaded)
    points = {"anchors": [(a, b, encode_time(seconds)) for a, b in CONTEXTS for seconds in ANCHORS],
              "held": sorted({row["point"] for row in ledger})}
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        record = {**identity, **measure(args.checkpoint, load_weights(MODEL_ARTIFACTS, artifact), points),
                  "wallSeconds": monotonic() - started}
    assert all(record[key] == value for key, value in identity.items())
    assert all(record[key] == old[key] for key in ("model", "revision", "files", "precision"))
    assert 0 < record["seconds"] <= record["wallSeconds"] <= CAP
    for report in record["reports"]:
        assert all([tuple(row[:3]) for row in report["phases"][phase]] == planned for phase, planned in points.items())
    output = {**record, "scores": score(record, ledger, metadata, old["reports"])}
    if args.verify:
        verify_or_print(json.loads(canonical(output)), args.verify)
    else:
        print(canonical(output).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
