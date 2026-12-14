"""Verify same-unit read-only instruments through the durable tool-memory API."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_cross_host_schema_recovery import audit, backup, create_tokens, options
from rtm_decimal_measurement_trial import http_payload, http_tool, mcp_payload, mcp_tool
from rtm_minimum_scope_recovery import refused
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve


PROFILES = ("east", "west")
GRID = tuple(product((-20, -8, 4, 12, 28, 52, 66, 74), PROFILES))
SEED = ((4, "east"), (28, "east"), (28, "west"), (74, "west"))
HELD = ((7, "east"), (17, "east"), (44, "west"), (61, "west"))
UNIT = {"unit": "meter", "places": 2}
GROUP = [{**UNIT, "paths": [["usage"]]}]
SCHEMA = ToolSchema({"type": "object", "required": ["usage", "profile"], "additionalProperties": False,
                     "properties": {"usage": {"type": "number"}, "profile": {"type": "string", "enum": list(PROFILES)}}},
                    decimal_groups=GROUP)
INSTRUMENTS = {"purpose": "Find why the requested amount is sometimes accepted and sometimes rejected.",
               "channels": {"appearance": "Read the decorative background palette identifier for the tool profile.",
                            "capacity": "Read the current maximum acceptable amount for the tool profile."}}


def payload(sample):
    amount, profile = sample
    return {"usage": amount/100, "profile": profile}


def read_measurement(database, name, sample):
    column = {"appearance": "theme", "capacity": "capacity"}[name]
    return database.execute(f"SELECT {column} FROM policy WHERE profile = ?", (sample[1],)).fetchone()[0]


class Case:
    def __init__(self, transport, typed):
        self.transport = transport
        self.typed = typed
        self.name = f"{transport}-{'typed' if typed else 'control'}"
        self.revision = 0
        self.channels = []

    def declaration(self):
        catalog = {**INSTRUMENTS, "decimal_channels": {"capacity": UNIT}} if self.typed else INSTRUMENTS
        return {"name": self.name, "schema": SCHEMA.document, "compound": False, "bounded_forecast": True,
                "decimal_measurements": GROUP, "instrumentation": catalog,
                "points": [{"payload": payload(point), "context": {}} for point in GRID]}

    def forecast(self, reader, database, sample, *, measured=True):
        values = {name: read_measurement(database, name, sample) for name in self.channels} if measured else {}
        code, body = reader.request("POST", f"{API}/{self.name}/forecast",
                                    {"schema_sha256": SCHEMA.digest, "payload": payload(sample), "context": {},
                                     "measurements": values})
        assert code == 200, (code, body)
        assert body["revision"] == self.revision
        return body

    def snapshot(self, reader, database):
        return [self.forecast(reader, database, point) for point in HELD]

    def send(self, writer, kind, **fields):
        entry = event(SCHEMA, f"event-{self.revision}", self.revision, kind, **fields)
        self.revision = append(writer, self.name, entry)["revision"]

    def plan(self, writer, route):
        code, body = writer.request("GET", f"{API}/{self.name}/{route}")
        assert code == 200 and body["revision"] == self.revision
        return body["plan"]

    def run(self, reader, writer, database, invoke, make_payload):
        def execute(sample):
            cap = read_measurement(database, "capacity", sample)
            return invoke(make_payload(sample[0]/100, cap/100, False))

        for sample in SEED:
            self.send(writer, "observe", point=GRID.index(sample), rejected=execute(sample))
        assert all(row["status"] == "abstained" for row in self.snapshot(reader, database))
        for _ in INSTRUMENTS["channels"]:
            plan = self.plan(writer, "instrument-plan")
            if plan is None:
                break
            name = plan["instrument"]
            assert plan.get("decimal") == (UNIT if self.typed and name == "capacity" else None)
            readings = [read_measurement(database, name, sample) for sample in GRID]
            self.send(writer, "measure", instrument=name, values=readings, plan_sha256=plan["plan_sha256"])
            self.channels.append(name)
        interventions, stale_refused = [], 0
        for _ in GRID:
            plan = self.plan(writer, "probe")
            if plan is None:
                break
            point, ticket = plan["point"], plan["plan_sha256"]
            score = execute(GRID[point])
            self.send(writer, "probe", point=point, rejected=score, plan_sha256=ticket)
            stale = event(SCHEMA, f"stale-{point}", self.revision, "probe", point=point, rejected=score, plan_sha256=ticket)
            assert append(writer, self.name, stale, expected=409)["error"] == "stale_probe"
            stale_refused += 1
            interventions.append({"request": GRID[point], "rejected": score})
        rows = self.snapshot(reader, database)
        labels = [execute(sample) for sample in HELD]
        covered = [p for p, row in enumerate(rows) if row["status"] == "predicted"]
        unavailable = all(self.forecast(reader, database, point, measured=False)["status"] == "abstained"
                          for point in HELD)
        return {"scope": self.name, "typed": self.typed, "measurements_acquired": tuple(self.channels),
                "interventions": interventions, "old_plans_refused": stale_refused, "missing_readings_withheld": unavailable,
                "correct": sum(int(rows[p]["probability"] >= .5) == labels[p] for p in covered),
                "wrong": sum(int(rows[p]["probability"] >= .5) != labels[p] for p in covered),
                "withheld": len(HELD)-len(covered), "retained": rows, "actual_tool_outcomes": labels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    cases = [Case(transport, typed) for transport, typed in product(("openapi", "mcp"), (False, True))]
    with TemporaryDirectory(prefix="rtm-decimal-instruments-") as root, closing(sqlite3.connect(":memory:")) as source:
        source.execute("CREATE TABLE policy (profile TEXT PRIMARY KEY, capacity INTEGER NOT NULL, theme INTEGER NOT NULL)")
        source.executemany("INSERT INTO policy VALUES (?, ?, ?)", (("east", 12, 8), ("west", 52, 4)))
        args.directory = directory = Path(root)
        manifest = directory / "manifest.json"
        scopes = [case.declaration() for case in cases]
        manifest.write_text(json.dumps({"scopes": scopes}))
        credentials = create_tokens(directory)
        database, restored = (directory / name for name in ("active.sqlite3", "restore.sqlite3"))
        cli = options(args)
        with http_tool() as (_, http, _), mcp_tool() as (_, mcp, _), serve(directory, cli, database, *credentials) as (_, reader, writer):
            transports = {"openapi": (http, http_payload), "mcp": (mcp, mcp_payload)}
            results = [case.run(reader, writer, source, *transports[case.transport]) for case in cases]
            backup(database, restored)
        with serve(directory, cli, restored, *credentials) as (_, reader, writer):
            assert all(case.snapshot(reader, source) == row["retained"] for case, row in zip(cases, results, strict=True))
            for case, row in zip(cases, results, strict=True):
                if case.typed and "capacity" in case.channels:
                    case.send(writer, "unmeasure", instrument="capacity")
                    case.channels.remove("capacity")
                    row["withdrawn_withheld"] = all(p["status"] == "abstained" for p in case.snapshot(reader, source))
        audited = audit(restored, args)
        assert audited == {case.name: case.revision for case in cases}
        invalid = directory / "wrong-unit.json"
        wrong = cases[1].declaration()
        wrong["instrumentation"]["decimal_channels"] = {"capacity": {**UNIT, "unit": "liter"}}
        invalid.write_text(json.dumps({"scopes": [scopes[0], wrong, *scopes[2:]]}))
        refused(directory, ("--checkpoint", args.checkpoint, "--schema-manifest", invalid, "--memory-weights", args.weights),
                restored, credentials, "Decimal instruments must share a declared request unit and precision.")
    passed = all(row["wrong"] == 0 and row["missing_readings_withheld"] and "capacity" in row["measurements_acquired"]
                 and (row["correct"] >= 3 and row["old_plans_refused"] and row.get("withdrawn_withheld") if row["typed"]
                      else row["withheld"] == len(HELD)) for row in results)
    print(json.dumps({"run": 320, "decision": "keep" if passed else "discard", "seconds": monotonic()-started,
                      "rows": results, "restored_responses": len(cases)*len(HELD), "audit": audited,
                      "wrong_unit_refused": True, "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
