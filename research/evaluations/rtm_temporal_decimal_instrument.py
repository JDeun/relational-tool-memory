"""Test whether a new epoch can recover using same-unit read-only measurements."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_cross_host_schema_recovery import audit, create_tokens, options
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve
from rtm_temporal_hidden_variable import CATALOG, DOCUMENT, GRID, Scenario


UNIT = {"unit": "credit", "places": 3}
GROUP = [{**UNIT, "paths": [["units"]]}]
SCHEMA = ToolSchema({**DOCUMENT, "properties": {**DOCUMENT["properties"], "units": {"type": "number"}}},
                    decimal_groups=GROUP)


def payload(point):
    units, profile = GRID[point]
    return {"units": units*7/1000, "profile": profile}


class DecimalScenario(Scenario):
    def __init__(self, index, typed):
        super().__init__(index, SCHEMA)
        self.scope += "-typed" if typed else "-control"
        self.typed = typed

    def declaration(self):
        catalog = {**CATALOG, "decimal_channels": {"quota": UNIT}} if self.typed else CATALOG
        return {"name": self.scope, "schema": SCHEMA.document, "compound": False, "decimal_measurements": GROUP,
                "points": [{"payload": payload(i), "context": {}} for i in range(len(GRID))],
                "temporal_probe_points": self.probe, "instrumentation": catalog}

    def forecast(self, reader, point, **fields):
        code, body = reader.request("POST", f"{API}/{self.scope}/forecast",
                                    {"schema_sha256": SCHEMA.digest, "payload": payload(point), "context": {}, **fields})
        assert code == 200 and body["revision"] == self.revision, (code, body)
        return body

    @staticmethod
    def measure(db, instrument, point):
        value = Scenario.measure(db, instrument, point)
        return value*7 if instrument == "quota" else value

    def held_predictions(self, db, reader, names):
        return [self.forecast(reader, point, measurements={name: self.measure(db, name, point) for name in names})
                for point in self.held]

    def resolve(self, reader, writer):
        acquired, no_receipt, mismatches, intervention = [], 0, 0, 0
        with closing(self.tool()) as source:
            for _ in CATALOG["channels"]:
                plan = self.plan(writer, "instrument-plan")["plan"]
                if plan is None:
                    break
                name = plan["instrument"]
                assert plan.get("decimal") == (UNIT if self.typed and name == "quota" else None)
                self.send(writer, "measure", **self.receipt(source, plan))
                acquired.append(name)
            status = self.plan(writer, "temporal-plan")
            for _ in self.probe:
                plan = status["plan"]
                if plan is None:
                    break
                point = plan["point"]
                assert plan["kind"] == "refine" and point in self.probe
                expected = {name: self.measure(source, name, point) for name in acquired}
                assert plan["measurements"] == expected
                args = {"point": point, "rejected": self.execute(source, point), "plan_sha256": plan["plan_sha256"]}
                path = f"{API}/{self.scope}/events"
                wrong = event(SCHEMA, f"absent-{point}", self.revision, "temporal_result", **args)
                code, response = writer.request("POST", path, wrong)
                assert code == 409 and response["error"] == "temporal_measurements_changed"
                no_receipt += 1
                wrong = event(SCHEMA, f"wrong-{point}", self.revision, "temporal_result", **args,
                              measurements={**expected, "quota": expected["quota"] + 1})
                code, response = writer.request("POST", path, wrong)
                assert code == 409 and response["error"] == "temporal_measurements_changed"
                mismatches += 1
                self.send(writer, "temporal_result", **args, measurements=expected)
                intervention += 1
                status = self.plan(writer, "temporal-plan")
            predictions = self.held_predictions(source, reader, acquired)
            actual = [self.execute(source, point) for point in self.held]
        correct = sum(row["status"] == "predicted" and int(row["probability"] >= .5) == label
                      for row, label in zip(predictions, actual, strict=True))
        wrong = sum(row["status"] == "predicted" for row in predictions) - correct
        return {"scope": self.scope, "typed": self.typed, "epoch": status["epoch"], "phase": status["phase"],
                "channels": acquired, "queries": len(actual), "correct": correct, "wrong": wrong, "replicas": predictions,
                "confirmed_interventions": intervention, "no_receipt_refused": no_receipt, "mismatched_reading_refused": mismatches}


def run_experiment(indices):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    cases = [DecimalScenario(index, typed) for index, typed in product(indices, (False, True))]
    with TemporaryDirectory(prefix="rtm-decimal-epoch-") as root:
        args.directory = directory = Path(root)
        database = directory / "events.sqlite3"
        (directory / "manifest.json").write_text(json.dumps({"scopes": [case.declaration() for case in cases]}))
        credentials, cli = create_tokens(directory), options(args)
        with serve(directory, cli, database, *credentials) as (process, reader, writer):
            for case in cases:
                case.trigger(reader, writer)
            release = cases[1]
            plan = release.plan(writer, "instrument-plan")["plan"]
            with closing(release.tool()) as source:
                receipt = release.receipt(source, plan)
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, cli, database, *credentials) as (process, reader, writer):
            old = event(SCHEMA, "old-process", release.revision, "measure", **receipt)
            assert append(writer, release.scope, old, expected=409)["error"] == "stale_measurement"
            rows = [case.resolve(reader, writer) for case in cases]
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, cli, database, *credentials) as (_, reader, writer):
            for case, row in zip(cases, rows, strict=True):
                state = case.plan(writer, "temporal-plan")
                assert state["epoch"] == row["epoch"] and state["phase"] == row["phase"]
                with closing(case.tool()) as source:
                    assert case.held_predictions(source, reader, row["channels"]) == row["replicas"]
        audits = audit(database, args)
        assert audits == {case.scope: case.revision for case in cases}
    return {"seconds": monotonic()-started, "audits": audits, "old_process_refused": True, "rows": rows,
            "approved_customer_cases": 0}


def main():
    report = run_experiment((0, 1))
    rows = report["rows"]
    typed = [row for row in rows if row["typed"]]
    passed = (sum(row["queries"] for row in typed) >= 16 and all(row["wrong"] == 0 and "quota" in row["channels"]
              and ((row["epoch"] == 1 and row["phase"] == "active" and row["confirmed_interventions"]
                    and row["correct"] / row["queries"] >= .75) if row["typed"]
                   else (row["epoch"] == 0 and row["phase"] == "measuring" and row["correct"] == 0)) for row in rows))
    print(json.dumps({"run": 321, "decision": "keep" if passed else "discard", **report}, indent=2))


if __name__ == "__main__":
    main()
