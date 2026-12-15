"""Verify a trained internal writer on the same durable evidence as the reference."""

import argparse
import json
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from rtm_atomic_stage_evidence import AtomicTrial, recover, withdraw
from rtm_learned_source_acquisition import seal
from rtm_schema_dual_instruments import MATCHED_WIDTH_PROFILES
from rtm_schema_release import serve
from rtm_schema_stage_transitions import declare, providers
from rtm_schema_versioned_execution import initialize
from rtm_versioned_executed_provenance import flip_stage

from rtm_service.ledger import Ledger

ROUTE = "learned-memory-comparison"
ABSTAINED = {"status": "abstained"}


def comparison(arm, index, *, policy=None, forecast=None, reader=False):
    attempt = sha256(f"rtm/521/{arm.name}/{index}".encode()).hexdigest()
    request = {"attempt": attempt, "policy_version": policy or arm.policy,
               "forecast": arm.query(index) if forecast is None else forecast}
    return arm.request("POST", ROUTE, request, reader=reader)


def paired_forecast(arm, index):
    status, result = comparison(arm, index)
    assert status == 200 and result["revision"] == arm.revision and result["policy_version"] == arm.policy
    reference = arm.predict(index)
    assert result["reference"] == {key: val for key, val in reference.items() if key != "revision"}
    return result


def same_predictions(arm, forecasts):
    return all(paired_forecast(arm, point) == {**result, "revision": arm.revision} for point, result in forecasts.items())


def held_trial(arm):
    arm.run_plan()
    probe = arm.probes[-1]
    repeated = arm.execute_point(probe["point"])
    assert repeated == probe["rejected"]
    arm.record(f"independent-witness-{arm.revision}", "observe", point=probe["point"], rejected=repeated)
    points = [point for point, row in enumerate(arm.rows) if row["bad"] and point not in arm.touched]
    assert len(points) >= 12
    predictions = {point: paired_forecast(arm, point) for point in points}
    assert all(value["reference"]["status"] == "tentative" for value in predictions.values())
    commitment = seal(predictions)
    actual = {point: arm.execute_point(point) for point in points}
    scores = {}
    coverage = {}
    for variant in ("learned", "reference"):
        coverage[variant] = sum("probability" in result[variant] for result in predictions.values())
        scores[variant] = mean((predictions[point][variant].get("probability", .5) - outcome)**2 for point, outcome in actual.items())
    arm.record(f"reverse-{arm.revision}", "correct", target=probe["event_id"], rejected=1 - probe["rejected"])
    invalidated = {}
    for point in points:
        status, result = comparison(arm, point)
        assert status == 200
        invalidated[point] = result["learned"] == result["reference"] == ABSTAINED
    assert all(invalidated.values())
    confirmed = arm.execute_point(probe["point"])
    assert confirmed == probe["rejected"]
    arm.record(f"restore-{arm.revision}", "correct", target=probe["event_id"], rejected=confirmed)
    assert same_predictions(arm, predictions)
    return {"held": len(points), "predictions": predictions, "commitment": commitment, "outcomes": actual,
            "brier": scores, "coverage": coverage, "abstainedOnContradiction": sum(invalidated.values()),
            "independentReexecutionRestored": len(points)}


def verify_guards(arm, point):
    wrong_measurements = arm.query(point)
    first = next(iter(wrong_measurements["measurements"]))
    wrong_measurements["measurements"][first] ^= 1
    alias = arm.query(point)
    payload = alias["payload"]["batch"] if arm.nesting else alias["payload"]
    alias["payload"] = {"batch": {**payload, "batch": 999}} if arm.nesting else {**payload, "batch": 999}
    for reply in (comparison(arm, point, policy="older-policy"), comparison(arm, point, forecast=wrong_measurements),
                  comparison(arm, point, forecast=alias)):
        assert reply[0] == 200 and reply[1]["learned"] == reply[1]["reference"] == ABSTAINED
    assert comparison(arm, point, reader=True)[0] == 401
    return {"readerRejected": True, "oldPolicyAbstained": True, "wrongMeasurementAbstained": True, "aliasAbstained": True}


def verify_concurrent(arms, reports):
    options = [(name, point) for name, report in reports.items() for point in report["predictions"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        def capture(item):
            name, index = item
            return name, index, comparison(arms[name], index)

        returned = list(pool.map(capture, options * 3))
    for name, index, (code, result) in returned:
        assert code == 200 and result["revision"] == arms[name].revision
        if name == "http":
            assert result["learned"] == result["reference"] == ABSTAINED
        else:
            assert result == {**reports[name]["predictions"][index], "revision": arms[name].revision}
    return len(returned)


def run(checkpoint, weights, release):
    with TemporaryDirectory(prefix="rtm-durable-learned-comparison-") as folder:
        root = Path(folder)
        paths = {name: root / f"{name}.sqlite" for name in ("http", "mcp")}
        for path in paths.values():
            initialize(path, MATCHED_WIDTH_PROFILES)
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        (root / "viewer").write_text(viewer)
        (root / "executor").write_text(executor)
        database, manifest = root / "ledger.sqlite", root / "scopes.json"
        common = ("--checkpoint", str(checkpoint), "--memory-weights", str(weights), "--schema-manifest", str(manifest))
        options = (*common, *(arg for name in paths for arg in ("--versioned-execution-scope", name)))
        with providers(paths) as actual:
            cases = {name: declare(name, transport) for name, transport in actual.items()}
            for definition, _, _ in cases.values():
                definition["learned_memory_comparison"] = True
                definition["instrumentation"]["stage_diagnostics"]["atomic"] = True
            manifest.write_text(json.dumps({"scopes": [case[0] for case in cases.values()]}))
            with serve(root, options, database, viewer, executor, startup_timeout=180) as (process, read, write):
                ledger = Ledger(database)
                arms = {name: AtomicTrial(read, write, actual[name], cases[name], ledger) for name in paths}
                reports = {name: held_trial(arm) for name, arm in arms.items()}
                for name, arm in arms.items():
                    reports[name]["guards"] = verify_guards(arm, next(iter(reports[name]["predictions"])))
                stable = ledger.get("mcp")
                arm = arms["http"]
                previous = reports["http"]["predictions"]
                direct = {point: arm.predict(point) for point in previous}
                withdrawn = withdraw(arm, previous)
                concurrent = verify_concurrent(arms, reports)
                assert ledger.get("mcp") == stable
                process.kill()
                assert process.wait(timeout=20) < 0
        with providers(paths) as reopened, serve(root, options, database, viewer, executor, startup_timeout=180) as (_, read, write):
            for trial in arms.values():
                trial.reads, trial.writes = read, write
            assert ledger.get("mcp") == stable and same_predictions(arms["mcp"], reports["mcp"]["predictions"])
            status, missing = comparison(arm, next(iter(previous)))
            assert status == 200 and missing["learned"] == missing["reference"] == ABSTAINED
            restored = recover(arm, reopened["http"], direct, withdrawn)
            assert same_predictions(arm, previous)
            old_version = arm.policy
            flip_stage(paths["http"])
            arm.activate_current_policy()
            for policy in (old_version, arm.policy):
                code, result = comparison(arm, next(iter(previous)), policy=policy)
                assert code == 200 and result["learned"] == result["reference"] == ABSTAINED
            assert ledger.get("mcp") == stable and same_predictions(arms["mcp"], reports["mcp"]["predictions"])
        audited = json.loads(subprocess.check_output([sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *common],
                                                      timeout=180))
        assert audited == {name: arm.revision for name, arm in arms.items()}
        deltas = {name: row["brier"]["reference"] - row["brier"]["learned"] for name, row in reports.items()}
        gain = mean(deltas.values())
        return {"run": 521, "releaseCommit": release, "comparisonPathAccepted": True, "adoptForDecisions": gain >= .01 and min(deltas.values()) >= -.005,
                "gain": gain, "gainByProvider": deltas, "cohorts": reports, "concurrentReads": concurrent,
                "restartRestored": restored, "rolloverAbstained": True, "siblingUnchanged": True, "audit": audited}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.checkpoint.resolve(), args.weights.resolve(), args.release_commit), indent=2, sort_keys=True))
