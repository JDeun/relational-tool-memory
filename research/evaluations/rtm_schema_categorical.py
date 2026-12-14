"""Compare categorical and length-only schema memories on a native tool."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
from random import Random
import secrets
import signal
import sqlite3
from statistics import mean
from subprocess import run
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve


MODES = ("copy", "read", "scan", "send")
DECLARATION = {
    "$defs": {"operation": {"type": "string", "enum": list(MODES)}},
    "type": "object",
    "required": ["job"],
    "properties": {"job": {
        "type": "object", "required": ["operation", "units"],
        "properties": {"operation": {"$ref": "#/$defs/operation"}, "units": {"type": "integer"}},
    }},
}
SCHEMA = ToolSchema(DECLARATION)
COVERAGE_MODES = ("hold", "pass", "sync", "wait")
COVERAGE_DECLARATION = {**DECLARATION, "$defs": {"operation": {"type": "string", "enum": list(COVERAGE_MODES)}}}
COVERAGE_SCHEMA = ToolSchema(COVERAGE_DECLARATION)


def fixture(number, coverage=False):
    modes = COVERAGE_MODES if coverage else MODES
    blocked = modes[number % len(modes)]
    quota = 1 + (number // 2) % 4 if coverage else 1 + number // len(modes)
    both = number % 2 == 0 if coverage else True
    commands = list(product(modes, range(7 if coverage else 6)))
    Random(f"rtm/{249 if coverage else 245}/{number}").shuffle(commands)
    payloads = [{"job": {"operation": key, "units": units}} for key, units in commands]
    alternative = modes[(number + 1) % len(modes)]
    observations = [commands.index((mode, quota + int(both))) for mode in (blocked, alternative)]
    return blocked, quota, payloads, observations, both


def execute(payload, blocked, quota, both):
    connective = "AND" if both else "OR"
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(f"""CREATE TABLE job(op TEXT, units INTEGER, limited TEXT, quota INTEGER,
                       CHECK(NOT (op = limited {connective} units > quota)))""")
        try:
            db.execute("INSERT INTO job VALUES (?, ?, ?, ?)",
                       (payload["job"]["operation"], payload["job"]["units"], blocked, quota))
        except sqlite3.IntegrityError:
            return 1
    return 0


def predictions(read, name, payloads, schema=SCHEMA):
    out = []
    for payload in payloads:
        status, value = read.request("POST", f"{API}/{name}/forecast",
                                     {"payload": payload, "context": {}, "schema_sha256": schema.digest})
        assert status == 200
        out.append(value)
    return out


def episode(read, write, name, world, schema):
    blocked, quota, payloads, initial, both = world
    used = set(initial)
    revision = 0
    for i in initial:
        receipt = event(schema, f"observed-{i}", revision, "observe", point=i, rejected=execute(payloads[i], blocked, quota, both))
        revision = append(write, name, receipt)["revision"]
    latest = None
    for i in range(4):
        status, data = write.request("GET", f"{API}/{name}/probe")
        assert status == 200 and data["revision"] == revision
        check = data["plan"]
        if check is None:
            break
        point = check["point"]
        assert point not in used
        left, right = (payloads[index]["job"] for index in (point, check["anchor"]))
        assert sum(left[key] != right[key] for key in left) == 1
        outcome = execute(payloads[point], blocked, quota, both)
        latest = event(schema, f"check-{i}", revision, "probe", point=point,
                       rejected=outcome, plan_sha256=check["plan_sha256"])
        revision = append(write, name, latest)["revision"]
        used.add(point)
    before = predictions(read, name, payloads, schema)
    if latest:
        correction = event(schema, "contrary", revision, "correct", target=latest["event_id"], rejected=1 - latest["rejected"])
        revision = append(write, name, correction)["revision"]
        assert [p.get("probability") for p in predictions(read, name, payloads, schema)] != [p.get("probability") for p in before]
        revision = append(write, name, {**correction, "event_id": "restored", "expected_revision": revision,
                                        "rejected": latest["rejected"]})["revision"]
        assert predictions(read, name, payloads, schema) == [{**row, "revision": revision} for row in before]
    return before, used


def replay(read, write, worlds, coverage):
    reports = []
    schema = COVERAGE_SCHEMA if coverage else SCHEMA
    for i, world in enumerate(worlds):
        old, used_old = episode(read, write, f"baseline-{i}", world, schema)
        new, used_new = episode(read, write, f"candidate-{i}", world, schema)
        blocked, quota, payloads, initial, both = world
        holdout = sorted(set(range(len(payloads))) - used_old - used_new)
        outcomes = [execute(payloads[index], blocked, quota, both) for index in holdout]
        arms = {}
        for label, rows in (("length", old), ("categorical", new)):
            values = [rows[index].get("probability") for index in holdout]
            arms[label] = {"brier": mean(((0.5 if value is None else value) - outcome)**2
                                        for value, outcome in zip(values, outcomes, strict=True)),
                           "covered": sum(value is not None for value in values)}
        reports.append({"scope": i, "withheld": len(holdout), "interventions": len(used_new) - len(initial), "arms": arms})
    return reports


def check_restart(common, directory, db, scopes, worlds, viewer, executor):
    name = "restart-probe"
    blocked, quota, payloads, initial, both = worlds[0]
    with serve(directory, common, db, viewer, executor) as (process, read, write):
        for revision, point in enumerate(initial):
            outcome = execute(payloads[point], blocked, quota, both)
            append(write, name, event(COVERAGE_SCHEMA, f"restart-{revision}", revision, "observe", point=point, rejected=outcome))
        forecasts = predictions(read, name, payloads, COVERAGE_SCHEMA)
        plan = write.request("GET", f"{API}/{name}/probe")
        assert plan[0] == 200 and plan[1]["plan"]["probe_policy"] == "coverage"
        process.kill()
        assert process.wait(timeout=15) == -signal.SIGKILL
    with serve(directory, common, db, viewer, executor) as (_process, read, write):
        assert predictions(read, name, payloads, COVERAGE_SCHEMA) == forecasts
        assert write.request("GET", f"{API}/{name}/probe") == plan
    modified = directory / "incorrect-policy"
    modified.write_text(json.dumps({"scopes": [{**scope, "probe_policy": "hypotheses"} for scope in scopes]}))
    command = [sys.executable, "-m", "rtm_service", "serve", *common[:-1], str(modified),
               "--db", str(db), "--token-file", str(directory / "viewer"), "--executor-token-file", str(directory / "executor")]
    attempt = run(command, capture_output=True, text=True, timeout=45)
    assert attempt.returncode != 0 and "different initial schema" in attempt.stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--coverage", action="store_true")
    args = parser.parse_args()
    signal.alarm(300)
    began = monotonic()
    worlds = [fixture(i, args.coverage) for i in range(24 if args.coverage else 12)]
    declaration = COVERAGE_DECLARATION if args.coverage else DECLARATION
    scopes = [{"name": f"{label}-{i}", "schema": declaration, "compound": True, "categorical": flag or args.coverage,
               **({"probe_policy": "coverage"} if flag and args.coverage else {}),
               "points": [{"payload": payload, "context": {}} for payload in world[2]]}
              for i, world in enumerate(worlds) for label, flag in (("baseline", False), ("candidate", True))]
    if args.coverage:
        scopes.append({**scopes[1], "name": "restart-probe"})
    with TemporaryDirectory(prefix="rtm-categorical-") as tmp:
        directory = Path(tmp)
        manifest = directory / "tools"
        manifest.write_text(json.dumps({"scopes": scopes}))
        viewer, executor = secrets.token_hex(32), secrets.token_hex(32)
        for role, secret in (("viewer", viewer), ("executor", executor)):
            path = directory / role
            path.touch(mode=0o600)
            path.write_text(secret)
        common = ("--checkpoint", str(args.checkpoint), "--memory-weights", str(args.weights), "--schema-manifest", str(manifest))
        db = directory / "evidence.sqlite3"
        with serve(directory, common, db, viewer, executor) as (_process, read, write):
            reports = replay(read, write, worlds, args.coverage)
        if args.coverage:
            check_restart(common, directory, db, scopes, worlds, viewer, executor)
    count = sum(row["withheld"] for row in reports)
    trials = sum(bool(row["interventions"]) for row in reports)
    scores = {label: sum(row["withheld"] * row["arms"][label]["brier"] for row in reports) / count
              for label in ("length", "categorical")}
    passed = trials >= 10 and count >= 96 and scores["categorical"] <= 0.08 and scores["length"] - scores["categorical"] >= 0.12
    if args.coverage:
        scores = {"hypotheses": scores["length"], "coverage": scores["categorical"]}
        covered = {label: sum(row["arms"][key]["covered"] for row in reports) / count
                   for label, key in (("hypotheses", "length"), ("coverage", "categorical"))}
        passed = count >= 96 and covered["coverage"] - covered["hypotheses"] >= 0.08 and scores["coverage"] - scores["hypotheses"] <= 0.003
    else:
        covered = {label: sum(row["arms"][label]["covered"] for row in reports) / count for label in scores}
    print(json.dumps({"run": 249 if args.coverage else 245, "seconds": monotonic() - began,
                      "decision": "keep" if passed else "discard", "coverage": covered,
                      "scopesWithInterventions": trials, "withheld": count, "brier": scores,
                      "exactRevisionRecovery": True, "trials": reports}, indent=2))


if __name__ == "__main__":
    main()
