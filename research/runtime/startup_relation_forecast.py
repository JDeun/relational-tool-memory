import argparse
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
from operational_ci_forecast import CAP, CUTOFF, MIN_SUPPORT, MODEL_ARTIFACTS, as_time, average_duration, cohort, mean_absolute, snapshot, supported
from phase_relation_forecast import ANCHORS, encode_time, interpolate, measure_with_anchors, ordered, score
from qwen_causal_relation_memory import measure
from qwen_joint_pair import parent_record
from qwen_joint_pair_cue import frozen_readout
from qwen_joint_pair_receipts import load_weights
from qwen_joint_triple_readout import CONTEXTS, QUESTIONS, addressed
from qwen_joint_triple_transfer import RESULTS
from two_mode_factorized import verify_or_print


PROBES = ("Reproduce uncertainty and failure in unlabeled calibration", "Reproduce posterior predictive comparisons and grid refinement",
          "Replay paired label and setting-state audits")
FEATURES = (("prefix",), ("prefix", "plan"), ("prefix", "step", "plan"), ("prefix", "step", "plan", "scale"))
HOLD_LIMIT = "2026-12-11T10:40:00Z"
DISPATCH_COMMIT = "7ec705a"
END_LIMIT = "2026-12-11T14:00:00Z"


def capture(paths, hold=False):
    cutoff = END_LIMIT if hold else CUTOFF
    metadata = {"cutoff": cutoff, "runs": [], "probes": {}}
    for path in paths:
        part = snapshot(path, size=None, cutoff=cutoff)
        metadata.update(repository=part["repository"], workflow=part["workflow"])
        metadata["runs"].extend(part["runs"])
        for line in path.read_text().splitlines():
            row = json.loads(line)
            for job in row["jobs"]:
                readings = metadata["probes"][str(job["id"])] = {}
                for step in job["steps"]:
                    start, finish = step["started_at"], step["completed_at"]
                    if step["name"] in PROBES and job["started_at"] and start and finish and step["conclusion"] == "success":
                        elapsed = as_time(finish) - as_time(job["started_at"])
                        if 0 < elapsed <= 60:
                            readings[step["name"]] = (finish, elapsed, as_time(finish) - as_time(start))
    assert len({row["run"] for row in metadata["runs"]}) == len(metadata["runs"])
    if hold:
        assert all(CUTOFF <= row["created"] <= HOLD_LIMIT or (row["event"] == "workflow_dispatch"
                   and row["commit"].startswith(DISPATCH_COMMIT)) for row in metadata["runs"])
        assert sum(row["event"] == "workflow_dispatch" for row in metadata["runs"]) <= 8
    return metadata


def time_series(source):
    rows, excluded = cohort(source, source["cutoff"])
    metadata = {row["run"]: row for row in source["runs"]}
    for row in rows:
        original = metadata[row["run"]]
        row.update(steps=original["steps"], readings=source["probes"][str(row["job"])], event=original["event"])
    return rows, excluded


def available(rows, probe, instant):
    return [row for row in rows if row["end"] <= instant and row["steps"] is not None and probe in row["readings"]]


def features(row, probe, columns):
    _, prefix, step = row["readings"][probe]
    values = {"prefix": prefix, "step": step, "plan": row["steps"], "scale": prefix * row["steps"]}
    return [values[key] for key in columns]


def predict(history, row, probe, columns):
    data = torch.tensor([features(item, probe, columns) for item in history], dtype=torch.float64)
    outcome = torch.tensor([item["seconds"] for item in history], dtype=torch.float64)
    center = data.mean(0)
    scale = data.std(0, correction=0).clamp_min(1e-6)
    design = torch.cat((torch.ones(len(data), 1, dtype=torch.float64), (data - center) / scale), dim=1)
    regularizer = torch.diag(torch.tensor([0, *([1.0] * len(columns))], dtype=torch.float64))
    coefficients = torch.linalg.solve(design.T @ design + regularizer, design.T @ outcome)
    normalized = (torch.tensor(features(row, probe, columns), dtype=torch.float64) - center) / scale
    return round((coefficients[0] + normalized @ coefficients[1:]).item(), 3)


def choose(development):
    common = [row for row in development[3 * len(development) // 5:]
              if row["steps"] is not None and all(probe in row["readings"] for probe in PROBES)]
    assert len(common) >= 24

    def development_error(probe, columns):
        predictions = []
        for row in common:
            history = available(development, probe, row["readings"][probe][0])
            assert len(history) >= MIN_SUPPORT
            predictions.append(predict(history, row, probe, columns))
        return mean_absolute(predictions, [row["seconds"] for row in common])

    probe, columns = min(product(PROBES, FEATURES), key=lambda pair: development_error(*pair))

    def single_error(index):
        predictions = []
        for row in common:
            history = available(development, probe, row["readings"][probe][0])
            match = supported(history, row, (index,))
            predictions.append(average_duration(match if len(match) >= MIN_SUPPORT else history))
        return mean_absolute(predictions, [row["seconds"] for row in common])

    return probe, columns, min(range(5), key=single_error), len(common)


def forecasts(training, test):
    development, _ = time_series(training)
    held, excluded = time_series(test)
    probe, columns, single, dev_support = choose(development)
    ledger, missing = [], 0
    for row in held:
        if row["steps"] is None or probe not in row["readings"]:
            missing += 1
            continue
        instant, elapsed, duration = row["readings"][probe]
        history = available(development, probe, instant)
        assert len(history) >= MIN_SUPPORT
        match = supported(history, row, (single,))
        direct = min(900, max(300, predict(history, row, probe, columns)))
        fast = int(elapsed <= median(item["readings"][probe][1] for item in history))
        ledger.append({"run": row["run"], "event": row["event"], "job": row["job"], "actual": row["outcome"],
                       "forecastAt": instant, "completedAt": row["end"], "prefix": elapsed, "stepSeconds": duration,
                       "steps": row["steps"], "seconds": row["seconds"], "historySize": len(history),
                       "point": (row["x"][0], fast, encode_time(direct)), "phaseDirect": direct,
                       "linear": predict(history, row, probe, ("plan",)), "prefixOnly": predict(history, row, probe, ("prefix",)),
                       "mean": average_duration(history), "recent": average_duration(ordered(history)[-12:]),
                       "single": average_duration(match if len(match) >= MIN_SUPPORT else history)})
    return ledger, {"probe": probe, "relation": columns, "singleField": single, "development": len(development),
                    "candidateComparisonRows": dev_support, "held": len(ledger), "missingProbe": missing, "excluded": excluded}


def scored(record, ledger, metadata, old):
    result = score(record, ledger, metadata, old)
    prefix_only = mean_absolute([row["prefixOnly"] for row in ledger], [row["seconds"] for row in ledger])
    result["probeElapsedSeconds"] = {"median": median(row["prefix"] for row in ledger),
                                     "max": max(row["prefix"] for row in ledger)}
    for report in result["reports"]:
        report["gainVsPrefixOnly"] = prefix_only - report["mae"]
    result["controls"]["prefixOnly"] = prefix_only
    strata = {}
    for group, is_dispatch in (("passive", False), ("validationRuns", True)):
        indices = [i for i, row in enumerate(ledger) if (row["event"] == "workflow_dispatch") == is_dispatch]
        if indices:
            y = [ledger[i]["seconds"] for i in indices]
            strata[group] = {"n": len(indices), "meanAbsErrors": [mean_absolute([r["values"][i] for i in indices], y)
                                                                for r in result["reports"]],
                             "controls": {key: mean_absolute([ledger[i][key] for i in indices], y)
                                          for key in ("phaseDirect", "mean", "recent", "single", "prefixOnly")}}
    result["strata"] = strata
    return result


def check_receipt(result, receipt, parent_digest):
    assert receipt["parentDigest"] == parent_digest and receipt["probe"] == result["probe"]
    assert set(receipt["relation"]) == set(result["relation"])
    by_job = {row["job"]: row for row in receipt["forecasts"]}
    checked = 0
    maximum = 0.0
    for i, view in enumerate(result["ledger"]):
        if view["event"] != "workflow_dispatch":
            continue
        saved = by_job[view["job"]]
        assert saved["run"] == view["run"] and saved["forecastAt"] == view["forecastAt"]
        assert tuple(saved["address"]) == view["point"]
        assert view["forecastAt"] <= receipt["capturedAt"] <= receipt["readAt"] < view["completedAt"]
        for evaluated, frozen in zip(result["reports"], saved["qwen"], strict=True):
            maximum = max(maximum, abs(evaluated["values"][i] - frozen))
        checked += 1
    assert maximum <= 0.05
    result["prospective"] = {"predictionsIssued": len(by_job), "completedAndChecked": checked, "maxReplayDelta": maximum}


def pending_points(development, operations):
    rows, _ = time_series(development)
    probe, columns, _, _ = choose(rows)
    result = []
    for run in operations["runs"]:
        if len(run["jobs"]) != 1 or run["steps"] is None:
            continue
        job = run["jobs"][0]
        reading = operations["probes"][str(job["id"])].get(probe)
        if job["status"] != "in_progress" or reading is None:
            continue
        history = available(rows, probe, reading[0])
        if len(history) < MIN_SUPPORT:
            continue
        sample = {"steps": run["steps"], "readings": {probe: reading}}
        elapsed = reading[1]
        fast = int(elapsed <= median(row["readings"][probe][1] for row in history))
        point = (int(run["event"] == "pull_request"), fast, encode_time(predict(history, sample, probe, columns)))
        result.append({"run": run["run"], "job": job["id"], "forecastAt": reading[0], "point": point})
    return probe, columns, result


def predict_pending(checkpoint, weights, development, operations):
    probe, columns, records = pending_points(development, operations)
    if not records:
        return {"probe": probe, "relation": columns, "forecasts": []}
    source = json.loads((RESULTS / "rtm-autoresearch-191.json").read_bytes())
    unique = sorted({row["point"] for row in records})

    def evaluate(read, _started):
        predictions = []
        for question, reference in zip(QUESTIONS, source["reports"], strict=True):
            decoded = {}
            for a in (0, 1):
                group = [(b, p) for left, b, p in unique if left == a]
                if not group:
                    continue
                odds = read([addressed(b, p) for b, p in group], question.replace("{a}", str(a)))
                for (b, p), value in zip(group, odds, strict=True):
                    anchors = [saved for left, right, _, saved in reference["phases"]["anchors"] if (left, right) == (a, b)]
                    decoded[a, b, p] = interpolate(ANCHORS, anchors, value)
            predictions.append([decoded[row["point"]] for row in records])
        return predictions

    measured = frozen_readout(checkpoint, weights, torch.device("cpu"), CAP, evaluate)
    for row, values in zip(records, zip(*measured["reports"], strict=True), strict=True):
        row["estimatedSeconds"] = values
    return {"probe": probe, "relation": columns, "forecasts": records, "modelSeconds": measured["seconds"]}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--snapshot", nargs="+", type=Path)
    modes.add_argument("--checkpoint", type=Path)
    modes.add_argument("--verify", type=Path)
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--live", type=Path)
    parser.add_argument("--reuse-anchors", action="store_true")
    args = parser.parse_args()
    if args.snapshot:
        print(canonical(capture(args.snapshot, args.hold)).decode())
        return
    started = monotonic()
    signal.alarm(CAP)
    torch.set_num_threads(1)
    train = (RESULTS / "rtm-autoresearch-192-development.json").read_bytes()
    parent, _, digest = parent_record(sha256(sys.stdin.buffer.read()).hexdigest())
    artifact = parent["stages"][1]["data"]["weights"]
    if args.live:
        if args.checkpoint is None:
            parser.error("--live requires --checkpoint")
        model = predict_pending(args.checkpoint, load_weights(MODEL_ARTIFACTS, artifact), json.loads(train), capture([args.live]))
        print(canonical(model).decode())
        signal.alarm(0)
        return
    test = (RESULTS / "rtm-autoresearch-192-holdout.json").read_bytes()
    receipt = (RESULTS / "rtm-autoresearch-192-prospective.json").read_bytes()
    old_bytes = (RESULTS / "rtm-autoresearch-183.json").read_bytes()
    old = json.loads(old_bytes)
    training, held = json.loads(train), json.loads(test)
    trained_ids = {row["run"] for row in training["runs"]}
    benchmark_ids = {row["run"] for run in (188, 190, 191)
                     for row in json.loads((RESULTS / f"rtm-autoresearch-{run}-inputs.json").read_bytes())["runs"]}
    assert len(trained_ids) == 360 and trained_ids == benchmark_ids
    assert trained_ids.isdisjoint(row["run"] for row in held["runs"])
    assert old["weightsDigest"] == artifact["sha256"] and old["scores"]["keep"]
    identity = {"run": "192", "developmentDigest": sha256(train).hexdigest(), "holdoutDigest": sha256(test).hexdigest(),
                "parentDigest": digest, "weightsDigest": artifact["sha256"], "oldCalibration": sha256(old_bytes).hexdigest(),
                "prospectiveDigest": sha256(receipt).hexdigest()}
    ledger, metadata = forecasts(training, held)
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
    assert all(record[key] == value for key, value in identity.items()) and 0 < record["seconds"] <= record["wallSeconds"] <= CAP
    assert all(record[key] == old[key] for key in ("model", "revision", "files", "precision"))
    for report in record["reports"]:
        assert all([tuple(row[:3]) for row in report["phases"][phase]] == planned for phase, planned in points.items())
    scores = scored(record, ledger, metadata, old["reports"])
    check_receipt(scores, json.loads(receipt), digest)
    output = {**record, "scores": scores}
    if args.verify:
        verify_or_print(json.loads(canonical(output)), args.verify)
    else:
        print(canonical(output).decode())
    signal.alarm(0)


if __name__ == "__main__":
    main()
