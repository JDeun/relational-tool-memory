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


def fixture(number):
    blocked, quota = MODES[number % len(MODES)], 1 + number // len(MODES)
    commands = list(product(MODES, range(6)))
    Random(f"rtm/245/{number}").shuffle(commands)
    payloads = [{"job": {"operation": key, "units": units}} for key, units in commands]
    alternative = MODES[(number + 1) % len(MODES)]
    observations = [commands.index((mode, quota + 1)) for mode in (blocked, alternative)]
    return blocked, quota, payloads, observations


def execute(payload, blocked, quota):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE job(op TEXT, units INTEGER, limited TEXT, quota INTEGER, CHECK(op <> limited OR units <= quota))")
        try:
            db.execute("INSERT INTO job VALUES (?, ?, ?, ?)",
                       (payload["job"]["operation"], payload["job"]["units"], blocked, quota))
        except sqlite3.IntegrityError:
            return 1
    return 0


def predictions(read, name, payloads):
    out = []
    for payload in payloads:
        status, value = read.request("POST", f"{API}/{name}/forecast",
                                     {"payload": payload, "context": {}, "schema_sha256": SCHEMA.digest})
        assert status == 200
        out.append(value)
    return out


def episode(read, write, name, world):
    blocked, quota, payloads, initial = world
    used = set(initial)
    revision = 0
    for i in initial:
        receipt = event(SCHEMA, f"observed-{i}", revision, "observe", point=i, rejected=execute(payloads[i], blocked, quota))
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
        outcome = execute(payloads[point], blocked, quota)
        latest = event(SCHEMA, f"check-{i}", revision, "probe", point=point,
                       rejected=outcome, plan_sha256=check["plan_sha256"])
        revision = append(write, name, latest)["revision"]
        used.add(point)
    before = predictions(read, name, payloads)
    if latest:
        correction = event(SCHEMA, "contrary", revision, "correct", target=latest["event_id"], rejected=1 - latest["rejected"])
        revision = append(write, name, correction)["revision"]
        assert [p.get("probability") for p in predictions(read, name, payloads)] != [p.get("probability") for p in before]
        revision = append(write, name, {**correction, "event_id": "restored", "expected_revision": revision,
                                        "rejected": latest["rejected"]})["revision"]
        assert predictions(read, name, payloads) == [{**row, "revision": revision} for row in before]
    return before, used


def replay(read, write, worlds):
    reports = []
    for i, world in enumerate(worlds):
        old, used_old = episode(read, write, f"length-{i}", world)
        new, used_new = episode(read, write, f"category-{i}", world)
        blocked, quota, payloads, initial = world
        holdout = sorted(set(range(len(payloads))) - used_old - used_new)
        outcomes = [execute(payloads[index], blocked, quota) for index in holdout]
        arms = {}
        for label, rows in (("length", old), ("categorical", new)):
            values = [rows[index].get("probability") for index in holdout]
            arms[label] = {"brier": mean(((0.5 if value is None else value) - outcome)**2
                                        for value, outcome in zip(values, outcomes, strict=True)),
                           "covered": sum(value is not None for value in values)}
        reports.append({"scope": i, "withheld": len(holdout), "interventions": len(used_new) - len(initial), "arms": arms})
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(300)
    began = monotonic()
    worlds = [fixture(i) for i in range(12)]
    scopes = [{"name": f"{label}-{i}", "schema": DECLARATION, "compound": True, "categorical": flag,
               "points": [{"payload": payload, "context": {}} for payload in world[2]]}
              for i, world in enumerate(worlds) for label, flag in (("length", False), ("category", True))]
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
        with serve(directory, common, directory / "evidence.sqlite3", viewer, executor) as (_process, read, write):
            reports = replay(read, write, worlds)
    count = sum(row["withheld"] for row in reports)
    trials = sum(bool(row["interventions"]) for row in reports)
    scores = {label: sum(row["withheld"] * row["arms"][label]["brier"] for row in reports) / count
              for label in ("length", "categorical")}
    passed = trials >= 10 and count >= 96 and scores["categorical"] <= 0.08 and scores["length"] - scores["categorical"] >= 0.12
    print(json.dumps({"run": 245, "seconds": monotonic() - began, "decision": "keep" if passed else "discard",
                      "scopesWithInterventions": trials, "withheld": count, "brier": scores,
                      "exactRevisionRecovery": True, "trials": reports}, indent=2))


if __name__ == "__main__":
    main()
