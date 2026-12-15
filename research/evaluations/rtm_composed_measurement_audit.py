"""Verify sealed traces, matched cost and restored physical compositions."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from rtm_competing_relation_probes import reverse_effects
from rtm_composed_measurement_relations import (
    CONTROLS,
    GUARD_CONTROLS,
    binding_channel,
    extrapolate,
    summarize,
)
from rtm_learned_source_acquisition import seal
from rtm_measured_relation_followup import METERS
from rtm_physical_measurement_composition import CHANGES, expected_changes


def verify_plans(report, calibration):
    rows = report["rows"]
    guarded = report["run"] == 488
    controls = GUARD_CONTROLS if guarded else CONTROLS
    methods = {"composed", *controls}
    excluded = {"labels", "group"}
    forecast_fields = {"forecasts", "afterSecond", "changedOnCorrection", "neuralChangedOnCorrection"}
    for name, removed in (("decisionCommitment", excluded | forecast_fields | {"afterFirst"}),
                          ("followupCommitment", excluded | forecast_fields), ("forecastCommitment", excluded)):
        assert seal([{key: value for key, value in row.items() if key not in removed} for row in rows]) == report[name]

    recorded = Counter()
    calls = 0
    for row in rows:
        assert set(row["first"]) == set(row["afterFirst"]) == set(row["afterSecond"]) == methods
        assert set(row["forecasts"]) == methods | {"pairs", "events"}
        allowed = set(row["approvedNative"]) | set(METERS)
        assert not allowed.intersection(row["queries"])
        for method, first in row["first"].items():
            second = row["afterFirst"][method]["following"]
            assert first != second and {first, second} <= allowed
            if method == "frozen_meter":
                assert first in METERS and second in METERS
            elif method == "frozen_greedy":
                assert first in METERS and second in row["approvedNative"]
            elif method == "binding_first":
                assert first == report["bindingInstrument"] == binding_channel(calibration)
            recorded["meter" if isinstance(first, str) else "native"] += 1
            recorded["meter" if isinstance(second, str) else "native"] += 1 + (method == "composed")
        calls += len(row["initial"]) + len(row["labels"])
    assert recorded == report["prospectiveCalls"] and report["independentRechecks"] == len(rows)
    assert calls + recorded["native"] == sum(report["actualCallsByTransport"].values())
    assert sum(len(row["labels"]) for row in rows) == report["heldRequests"]
    scores, intervals, gates, neural_gate = summarize(rows, guarded)
    assert gates == report["gates"] and neural_gate == report["neuralGate"] and all(gates.values()) == report["accepted"]
    for group, values in scores.items():
        assert all(abs(value - report["scores"][group][name]) < 1e-14 for name, value in values.items())
    for arm, limits in intervals.items():
        assert all(abs(x - y) < 1e-14 for x, y in zip(limits, report["pairedIntervals"][arm], strict=True))


def verify_interventions(report):
    masks = report["learnedMasks"]
    checks = 0
    for row in report["rows"]:
        baseline = row["baseline"]
        assert baseline == row["restored"]
        assert {tuple(change["axes"]) for change in row["changes"]} == set(CHANGES)
        assert row["linked"] == bool(baseline["measurements"][METERS.index("route_binding")])
        for change in row["changes"]:
            expected = expected_changes(baseline["measurements"], masks, change["axes"], lambda bits: sum(bits) % 2)
            assert change["measurements"] == change["expectedMeasurements"] == expected
            target = [list(reverse_effects(values, change["axes"])) if row["linked"] else values for values in baseline["outcomes"]]
            assert change["outcomes"] == change["expectedOutcomes"] == target
            checks += 1
    assert checks == report["settingInterventions"]
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration", type=Path)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    archived_calibration = args.calibration.read_bytes()
    result = json.loads(archived_calibration)
    assert result["run"] == 484 and result["accepted"]
    calibration = result["jointCalibration"]
    _, masks = extrapolate(calibration)
    for path in args.reports:
        report = json.loads(path.read_text())
        assert report["calibrationSha256"] == sha256(archived_calibration).hexdigest() and report["learnedMasks"] == masks
        if report["run"] == 487:
            print(f"R487 verified {verify_interventions(report)} setting interventions")
        else:
            assert report["run"] in (486, 488)
            verify_plans(report, calibration)
            print(f"R{report['run']} verified {report['heldRequests']} held-out tool outcomes")
