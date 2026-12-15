"""Verify archived route receipts, matched calls and prospective commitments."""

import argparse
import json
from collections import Counter
from pathlib import Path

from rtm_executed_route_provider import alternate, checked, payload
from rtm_executed_route_transfer import summarize
from rtm_learned_source_acquisition import seal
from rtm_workload_probe_transport import TRANSPORTS


def match_summary(recorded, verified):
    assert recorded.keys() == verified.keys()
    for key, values in verified.items():
        if isinstance(values, dict):
            assert all(abs(value - recorded[key][name]) < 1e-14 for name, value in values.items())
        else:
            assert all(abs(a - b) < 1e-14 for a, b in zip(values, recorded[key], strict=True))


def check_route(row, method, calibration):
    action = row["first"][method]
    step = row["afterFirst"][method]
    evidence = step["evidence"]
    number = row["world"]
    if isinstance(action, int):
        assert action in row["approvedNative"] and not evidence
        return
    if method == "declared":
        assert int(evidence["declared_store"] == row["sourceStore"]) == step["value"]
        return
    kind = int(action[-1])
    traced_steps = method == "steps"
    cell = 3 if traced_steps or action.startswith("trace3/") else 0
    marker = ("trace-steps-" if traced_steps else "trace-") + f"first-{number}-{method}"
    result, origin = checked(evidence, payload(number, kind, cell, 0, marker))
    assert result == 0
    attached = int(origin == row["sourceStore"])
    if traced_steps:
        mapping = calibration[str(int(alternate(number)))]
        axes = sorted(mapping[step_id] for step_id in evidence["executed_steps"])
        assert step["value"] == [attached, axes] and kind == row["target"]
    else:
        assert step["value"] == attached and "executed_steps" not in evidence


def audit(report):
    assert report["run"] in (492, 493)
    primary = "steps" if report["run"] == 493 else "trace"
    methods = {"trace", "fixed_trace", "declared", "ordinary"}
    if primary == "steps":
        methods.add(primary)
        assert set(report["stageCalibration"]) == {"0", "1"}
        assert all(sorted(values.values()) == [0, 1, 2] for values in report["stageCalibration"].values())
        assert report["calibrationCalls"] == 8
    excluded = {"group", "parser", "labels"}
    post = {"forecasts", "afterSecond", "changedOnCorrection"}
    for name, removed in (("decisionCommitment", excluded | post | {"afterFirst"}),
                          ("followupCommitment", excluded | post), ("forecastCommitment", excluded)):
        assert seal([{key: value for key, value in row.items() if key not in removed} for row in report["rows"]]) == report[name]
    sizes = Counter()
    for row in report["rows"]:
        assert set(row["first"]) == set(row["afterFirst"]) == set(row["afterSecond"]) == methods
        assert not set(row["approvedNative"]).intersection(row["queries"])
        assert row["first"]["declared"][-1] == row["first"]["trace"][-1]
        actions = [record["descriptor"][:4].index(1) for record in row["initialRecords"]]
        actions.extend(point // 4 for point in row["queries"])
        for method in methods:
            first = row["first"][method]
            followup = row["afterFirst"][method]["following"]
            assert followup in row["approvedNative"] and followup != first
            check_route(row, method, report.get("stageCalibration", {}))
            if method != "declared":
                actions.append(first // 4 if isinstance(first, int) else int(first[-1]))
            actions.extend([followup // 4] * (1 + (method == primary)))
        sizes.update(TRANSPORTS[(row["world"] + kind) % 2] for kind in actions)
    assert sizes == report["physicalTransportCalls"]
    assert len(report["rows"]) == report["metadataReads"] == report["independentRechecks"]
    assert sum(len(row["labels"]) for row in report["rows"]) == report["heldRequests"]
    assert all(check["differentRequestAndOldVersionRejected"] == 2 and check["executedStoreChangedAndRestored"]
               for check in report["versionControls"])
    scores, intervals, gates, neural = summarize(report["rows"], primary)
    assert gates == report["gates"] and neural == report["neuralGate"] and all(gates.values()) == report["accepted"]
    match_summary(report["scores"], scores)
    match_summary(report["pairedIntervals"], intervals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.reports:
        report = json.loads(path.read_text())
        audit(report)
        print(f"R{report['run']} verified {report['heldRequests']} held requests, exposure and matched calls")
