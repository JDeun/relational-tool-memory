"""Compare cold product readouts against a frozen checkout using the same ledger."""

import argparse
import json
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_atomic_stage_evidence import AtomicTrial
from rtm_binary_receipt_correction import baseline, conflict, correction, trial_client
from rtm_durable_learned_comparison import ABSTAINED, comparison, verify_guards
from rtm_learned_source_acquisition import seal
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import serve
from rtm_schema_stage_transitions import declare, providers
from rtm_schema_versioned_execution import initialize

from rtm_service.ledger import Ledger

BASE = "c21ef598f7517610da7f753bf7245a66de4bc94b"
BUILD_NAMES = ("baseline", "candidate")
MAX_DIFFERENCE = .00001


def measure(arms, reports, mode, block):
    options = [(name, index) for name, report in reports.items() for index in report["predictions"]]
    order = Random(52701 + block)
    order.shuffle(options)
    if mode == "single":
        options = [next(item for item in options if item[0] == name) for name in arms]

    def read(item):
        name, index = item
        arm = arms[name]
        started = monotonic()
        code, response = comparison(arm, index)
        latency = monotonic() - started
        assert code == 200 and response["revision"] == arm.revision and response["policy_version"] == arm.policy
        if mode == "pending" and name == "http":
            assert response["reference"] == response["learned"] == ABSTAINED
        else:
            expected = reports[name]["predictions"][index]
            assert response["reference"] == expected["reference"]
            assert response["learned"]["status"] == expected["learned"]["status"]
        return name, index, latency, response

    if mode == "single":
        observed = list(map(read, options))
    else:
        with ThreadPoolExecutor(max_workers=8) as work:
            observed = list(work.map(read, options * 2))
    forecasts = {name: {} for name in arms}
    for name, index, _, response in observed:
        assert forecasts[name].setdefault(index, response) == response
    times = sorted(latency for _, _, latency, _ in observed)
    latency = {"p95Seconds": times[(95 * len(times) + 99) // 100 - 1],
               "times": [[name, index, time] for name, index, time, _ in observed]}
    return latency, forecasts


def maximum_difference(baseline_forecasts, candidate_forecasts):
    max_delta = 0.0
    for name, rows in baseline_forecasts.items():
        assert rows.keys() == candidate_forecasts[name].keys()
        for point, before in rows.items():
            after = candidate_forecasts[name][point]
            assert {key: value for key, value in before.items() if key != "learned"} == {
                key: value for key, value in after.items() if key != "learned"}
            assert before["learned"]["status"] == after["learned"]["status"]
            first, second = (item["learned"].get("probability") for item in (before, after))
            if first is None:
                assert second is None
            else:
                assert second is not None and (first >= .5) == (second >= .5)
                max_delta = max(max_delta, abs(first - second))
    assert max_delta <= MAX_DIFFERENCE, max_delta
    return max_delta


def audit(database, common):
    return json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common],
                                              timeout=180))


def run(checkpoint, weights, base_checkout, release):
    candidate = Path(__file__).resolve().parents[2]
    assert candidate != base_checkout
    builds = dict(zip(BUILD_NAMES, (base_checkout, candidate), strict=True))
    with TemporaryDirectory(prefix="rtm-batch-comparison-") as folder:
        root = Path(folder)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, MATCHED_WIDTH_PROFILES)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        manifest = root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        snapshots = {mode: root / f"snapshot-{mode}.sqlite" for mode in ("healthy", "pending")}
        with providers(paths) as actual:
            cases = {name: declare(name, transport) for name, transport in actual.items()}
            for definition, _, _ in cases.values():
                definition.update(learned_memory_comparison=True, require_correction_receipts=True)
                definition["instrumentation"]["stage_diagnostics"]["atomic"] = True
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            database = root / "preparation.sqlite"
            with serve(root, options, database, viewer, executor, client_factory=trial_client, startup_timeout=180,
                       checkout=base_checkout) as (_, read, write):
                ledger = Ledger(database)
                arms = {name: AtomicTrial(read, write, actual[name], cases[name], ledger) for name in paths}
                reports = {name: baseline(arm) for name, arm in arms.items()}
                conditions = {mode: {} for mode in snapshots}
                conditions["healthy"] = {name: ledger.get(name) for name in paths}
                ledger.backup(snapshots["healthy"])
                reports["http"]["conflict"] = conflict(arms["http"], paths["http"], reports["http"])
                conditions["pending"] = {name: ledger.get(name) for name in paths}
                ledger.backup(snapshots["pending"])

            blocks = []
            canonical = {}
            for block, mode in enumerate(("healthy", "healthy", "healthy", "pending", "single")):
                order = BUILD_NAMES if block % 2 == 0 else BUILD_NAMES[::-1]
                snapshot = "healthy" if mode == "single" else mode
                measures, predictions = {}, {}
                for build in order:
                    database = root / f"trial-{block}-{build}.sqlite"
                    Ledger(snapshots[snapshot]).backup(database)
                    with serve(root, options, database, viewer, executor, client_factory=trial_client, startup_timeout=180,
                               checkout=builds[build]) as (_, read, write):
                        ledger = Ledger(database)
                        for name, arm in arms.items():
                            arm.reads, arm.writes, arm.ledger = read, write, ledger
                            arm.revision = conditions[snapshot][name][0]
                            assert ledger.get(name) == conditions[snapshot][name]
                        measures[build], predictions[build] = measure(arms, reports, mode, block)
                        assert all(ledger.get(name) == conditions[snapshot][name] for name in paths)
                        if mode == "healthy":
                            assert canonical.setdefault(build, predictions[build]) == predictions[build]
                        if mode == "pending" and build == "candidate":
                            candidate_reports = {name: {**report, "predictions": canonical[build][name]}
                                                 for name, report in reports.items()}
                            repaired = correction(arms["http"], arms["mcp"], candidate_reports["http"], candidate_reports["mcp"])
                            repaired["guards"].update(verify_guards(arms["http"], next(iter(reports["http"]["predictions"]))))
                            assert ledger.get("mcp") == conditions[snapshot]["mcp"]
                            repaired_db = database
                            repaired_revisions = {name: arm.revision for name, arm in arms.items()}
                delta = maximum_difference(predictions["baseline"], predictions["candidate"])
                blocks.append({"mode": mode, "order": order, "measures": measures,
                               "predictionSeals": {build: seal(value) for build, value in predictions.items()}, "maxDifference": delta})
        audited = audit(repaired_db, common)
        assert audited == repaired_revisions
        ratios = {}
        for mode in ("healthy", "pending", "single"):
            results = [block["measures"] for block in blocks if block["mode"] == mode]
            ratios[mode] = (median(row["candidate"]["p95Seconds"] for row in results)
                            / median(row["baseline"]["p95Seconds"] for row in results))
        survival = {name: {
            "sealed": report["seal"], "outcomes": report["outcomes"],
            "predictions": {build: response[name] for build, response in canonical.items()},
            "learnedBrier": {build: mean((response[name][point]["learned"]["probability"] - outcome)**2
                                        for point, outcome in report["outcomes"].items()) for build, response in canonical.items()},
            "referenceBrier": report["brier"]["reference"],
        } for name, report in reports.items()}
        return {"run": 527, "baseline": BASE, "release": release, "blocks": blocks, "ratios": ratios,
                "accepted": ratios["healthy"] <= .8 and ratios["pending"] <= 1.1 and ratios["single"] <= 2.5,
                "held": survival, "correction": repaired, "audit": audited}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--base-checkout", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    result = run(args.checkpoint.resolve(), args.weights.resolve(), args.base_checkout.resolve(), args.release_commit)
    print(json.dumps(result, sort_keys=True, indent=2))
