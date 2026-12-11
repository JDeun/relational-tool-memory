import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import signal
from statistics import median
import sys
from time import monotonic

import torch

from archive_triple_forecast import canonical
from operational_ci_forecast import CAP, MIN_SUPPORT, MODEL_ARTIFACTS, as_time, average_duration, mean_absolute, supported
from phase_relation_forecast import ANCHORS, capture, encode_time, interpolate, measure_with_anchors, ordered, score, time_cases
from qwen_causal_relation_memory import measure
from qwen_joint_pair import parent_record
from qwen_joint_pair_cue import frozen_readout
from qwen_joint_pair_receipts import load_weights
from qwen_joint_triple_readout import CONTEXTS, QUESTIONS, addressed
from qwen_joint_triple_transfer import RESULTS
from startup_relation_forecast import END_LIMIT
from two_mode_factorized import verify_or_print


PROBES = ("Verify revision-fenced restore and recover completed execution receipts",
          "Verify captured options during interleaved physical restores",
          "Run the equal-work M4 A and B pilot and replay its correction")


def snapshot(source, transfer=False):
    result = capture(source, size=None, cutoff=END_LIMIT) if transfer else capture(source)
    result["elapsed"], result["cleanup"] = {}, {}
    for line in source.read_text().splitlines():
        row = json.loads(line)
        plan = result["plans"][row["head_sha"]]
        for job in row["jobs"]:
            key = str(job["id"])
            result["elapsed"][key] = {}
            ends = []
            for step in job["steps"]:
                finish = step["completed_at"]
                if not finish or step["conclusion"] != "success" or step["name"] not in plan:
                    continue
                ends.append(finish)
                if step["name"] in PROBES:
                    elapsed = as_time(finish) - as_time(job["started_at"])
                    if 0 < elapsed <= 300:
                        result["elapsed"][key][step["name"]] = (finish, elapsed)
            if ends and job["completed_at"]:
                result["cleanup"][key] = max(0, as_time(job["completed_at"]) - as_time(max(ends)))
    return result


def series(source):
    rows, excluded = time_cases(source)
    by_run = {row["run"]: row for row in source["runs"]}
    for row in rows:
        key = str(row["job"])
        row.update(observed=source["elapsed"][key], cleanup=source["cleanup"].get(key, 0), event=by_run[row["run"]]["event"])
    return rows, excluded


def before(rows, current, probe):
    return [row for row in rows if row["end"] <= current["observed"][probe][0] and row["job"] != current["job"]]


def remaining(history, row, probe, amount):
    suffix = row["plan"][row["plan"].index(probe) + 1:]
    by_name = defaultdict(list)
    for prior in history:
        for label, seconds in prior["actualPhases"].items():
            by_name[label].append(seconds)
    elapsed = row["observed"][probe][1]
    supported_probe = by_name[probe]
    if len(supported_probe) < MIN_SUPPORT or median(supported_probe) <= 0:
        return average_duration(history), 0
    relative = row["actualPhases"][probe] / median(supported_probe)
    scale = 1 + amount * (max(0.5, min(2, relative)) - 1)
    known = [median(by_name[label]) for label in suffix if len(by_name[label]) >= MIN_SUPPORT]
    unknown_count = len(suffix) - len(known)
    fallback = median(known) if known else 0
    return elapsed + sum(seconds * (scale if seconds >= 3 else 1) for seconds in known) + unknown_count * fallback + median(
        item["cleanup"] for item in history), len(known)


def forecasts(development, held, transfer=None, more=None):
    past, _ = series(development)
    cases, excluded = series(held)
    split = 3 * len(cases) // 5
    train, test = past + cases[:split], cases[split:]
    train.sort(key=lambda row: (row["start"], row["job"]))
    common = [row for row in train[len(train) // 2:] if set(PROBES) <= row["observed"].keys()]
    assert len(common) >= 24
    target = [row["seconds"] for row in common]

    def estimated_error(probe, amount):
        return mean_absolute([remaining(before(train, row, probe), row, probe, amount)[0] for row in common], target)

    probe, amount = min(product(PROBES, (0, 0.5, 1)), key=lambda option: estimated_error(*option))

    def by_field(history, sample, index):
        match = supported(history, sample, (index,))
        return average_duration(match if len(match) >= MIN_SUPPORT else history)

    single = min(range(5), key=lambda index: mean_absolute([by_field(before(train, row, probe), row, index) for row in common], target))
    if transfer is not None:
        train = past + cases + series(more)[0]
        train.sort(key=lambda row: (row["start"], row["job"]))
        test, excluded = series(transfer)
        assert {row["run"] for row in train}.isdisjoint(row["run"] for row in test)
    ledger = []
    for row in test:
        if probe not in row["observed"]:
            continue
        history = before(train, row, probe)
        value, n = remaining(history, row, probe, amount)
        limit = min(900, max(300, value))
        instant, prefix = row["observed"][probe]
        second = int(row["actualPhases"][probe] <= median(item["actualPhases"][probe] for item in history if probe in item["actualPhases"]))
        ledger.append({"run": row["run"], "job": row["job"], "seconds": row["seconds"], "forecastAt": instant,
                       "supportedPhases": n, "prefix": prefix, "point": (row["x"][0], second, encode_time(limit)),
                       "phaseDirect": limit, "linear": remaining(history, row, probe, 0)[0],
                       "mean": average_duration(history), "recent": average_duration(ordered(history)[-12:]),
                       "single": by_field(history, row, single)})
        if transfer is not None:
            ledger[-1]["event"] = row["event"]
    return ledger, {"probe": probe, "speedWeight": amount, "development": len(train), "candidateComparisonRows": len(common),
                    "held": len(ledger), "unavailable": len(test) - len(ledger), "excluded": excluded}


def predict_live(checkpoint, weights, source, history):
    policy = json.loads((RESULTS / "rtm-autoresearch-193.json").read_bytes())["scores"]
    assert policy["keep"]
    probe, amount = policy["probe"], policy["speedWeight"]
    records = []
    for run in source["runs"]:
        if len(run["jobs"]) != 1:
            continue
        job = run["jobs"][0]
        key = str(job["id"])
        observed = source["elapsed"][key]
        if job["status"] != "in_progress" or job["end"] is not None or probe not in observed:
            continue
        plan = list(dict.fromkeys(source["plans"][run["commit"]]))
        if probe not in plan:
            continue
        phases = dict(source["timings"][key])
        if probe not in phases:
            continue
        instant, _ = observed[probe]
        prior = [row for row in history if row["end"] <= instant]
        levels = [row["actualPhases"][probe] for row in prior if probe in row["actualPhases"]]
        if len(levels) < MIN_SUPPORT:
            continue
        estimate, depth = remaining(prior, {"plan": plan, "observed": observed, "actualPhases": phases}, probe, amount)
        if not depth:
            continue
        address = (int(run["event"] == "pull_request"), int(phases[probe] <= median(levels)), encode_time(estimate))
        records.append({"run": run["run"], "job": job["id"], "forecastAt": instant, "point": address, "supportedPhases": depth})
    if not records:
        return {"probe": probe, "forecasts": []}
    reference = json.loads((RESULTS / "rtm-autoresearch-191.json").read_bytes())["reports"]
    addresses = sorted({row["point"] for row in records})

    def evaluate(read, _started):
        predictions = []
        for question, report in zip(QUESTIONS, reference, strict=True):
            decoded = {}
            for a in (0, 1):
                group = [(b, p) for left, b, p in addresses if left == a]
                if not group:
                    continue
                odds = read([addressed(b, p) for b, p in group], question.replace("{a}", str(a)))
                for (b, p), value in zip(group, odds, strict=True):
                    anchors = [saved for left, right, _, saved in report["phases"]["anchors"] if (left, right) == (a, b)]
                    decoded[a, b, p] = interpolate(ANCHORS, anchors, value)
            predictions.append([decoded[row["point"]] for row in records])
        return predictions

    measured = frozen_readout(checkpoint, weights, torch.device("cpu"), CAP, evaluate)
    for row, values in zip(records, zip(*measured["reports"], strict=True), strict=True):
        row["estimatedSeconds"] = values
    return {"probe": probe, "speedWeight": amount, "forecasts": records, "modelSeconds": measured["seconds"]}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--snapshot", type=Path)
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--verify", type=Path)
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--live", type=Path)
    parser.add_argument("--reuse-anchors", action="store_true")
    args = parser.parse_args()
    if args.snapshot:
        print(canonical(snapshot(args.snapshot, args.transfer)).decode())
        return
    started = monotonic()
    signal.alarm(CAP)
    torch.set_num_threads(1)
    train = (RESULTS / "rtm-autoresearch-193-development.json").read_bytes()
    held = (RESULTS / "rtm-autoresearch-193-cohort.json").read_bytes()
    old_bytes = (RESULTS / "rtm-autoresearch-183.json").read_bytes()
    old = json.loads(old_bytes)
    parent, _, digest = parent_record(sha256(sys.stdin.buffer.read()).hexdigest())
    artifact = parent["stages"][1]["data"]["weights"]
    assert old["weightsDigest"] == artifact["sha256"] and old["scores"]["keep"]
    training, test = json.loads(train), json.loads(held)
    if args.live:
        if args.checkpoint is None:
            parser.error("--live requires --checkpoint")
        extra = json.loads((RESULTS / "rtm-autoresearch-194-past.json").read_bytes())
        history = [row for origin in (training, test, extra) for row in series(origin)[0]]
        output = predict_live(args.checkpoint, load_weights(MODEL_ARTIFACTS, artifact), snapshot(args.live, True), history)
        print(canonical(output).decode())
        signal.alarm(0)
        return
    assert {row["run"] for row in training["runs"]}.isdisjoint(row["run"] for row in test["runs"])
    identity = {"run": "194" if args.transfer else "193", "developmentDigest": sha256(train).hexdigest(), "holdoutDigest": sha256(held).hexdigest(),
                "parentDigest": digest, "weightsDigest": artifact["sha256"], "oldCalibration": sha256(old_bytes).hexdigest()}
    transfer = more = None
    if args.transfer:
        later = (RESULTS / "rtm-autoresearch-194-holdout.json").read_bytes()
        extra = (RESULTS / "rtm-autoresearch-194-past.json").read_bytes()
        identity.update(transferDigest=sha256(later).hexdigest(), pastDigest=sha256(extra).hexdigest())
        transfer, more = json.loads(later), json.loads(extra)
    ledger, metadata = forecasts(training, test, transfer, more)
    points = {"anchors": [(a, b, encode_time(seconds)) for a, b in CONTEXTS for seconds in ANCHORS],
              "held": sorted({row["point"] for row in ledger})}
    if args.verify:
        record = json.loads(args.verify.read_bytes())
    else:
        weights = load_weights(MODEL_ARTIFACTS, artifact)
        if args.reuse_anchors:
            anchor_bytes = (RESULTS / "rtm-autoresearch-191.json").read_bytes()
            measured = measure_with_anchors(args.checkpoint, weights, points["held"], json.loads(anchor_bytes))
            measured["anchorDigest"] = sha256(anchor_bytes).hexdigest()
        else:
            measured = measure(args.checkpoint, weights, points)
        record = {**identity, **measured, "wallSeconds": monotonic() - started}
    if "anchorDigest" in record:
        anchor_bytes = (RESULTS / "rtm-autoresearch-191.json").read_bytes()
        assert record["anchorDigest"] == sha256(anchor_bytes).hexdigest()
        for report, anchor in zip(record["reports"], json.loads(anchor_bytes)["reports"], strict=True):
            assert report["phases"]["anchors"] == anchor["phases"]["anchors"]
    assert all(record[key] == value for key, value in identity.items())
    assert 0 < record["seconds"] <= record["wallSeconds"] <= CAP
    assert all(record[key] == old[key] for key in ("model", "revision", "files", "precision"))
    for report in record["reports"]:
        assert all([tuple(row[:3]) for row in report["phases"][phase]] == planned for phase, planned in points.items())
    scores = score(record, ledger, metadata, old["reports"])
    scores["probeElapsedSeconds"] = {"median": median(row["prefix"] for row in ledger), "max": max(row["prefix"] for row in ledger)}
    if args.transfer:
        strata = {}
        for group, dispatched in (("passive", False), ("validationRuns", True)):
            indices = [i for i, row in enumerate(ledger) if (row["event"] == "workflow_dispatch") == dispatched]
            if indices:
                y = [ledger[i]["seconds"] for i in indices]
                strata[group] = {"n": len(indices), "mae": [mean_absolute([row["values"][i] for i in indices], y)
                                                           for row in scores["reports"]]}
        scores["strata"] = strata
    output = {**record, "scores": scores}
    if args.verify:
        verify_or_print(json.loads(canonical(output)), args.verify)
    else:
        print(canonical(output).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
