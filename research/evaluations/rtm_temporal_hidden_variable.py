"""Exercise authorized read-only instruments on a new, unresolved temporal candidate."""

import argparse
from contextlib import closing
from itertools import product
import json
from pathlib import Path
import secrets
import signal
import sqlite3
from statistics import mean
from tempfile import TemporaryDirectory

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve
from rtm_unlogged_conditions import brier


GRID = list(product(range(19), (0, 1)))
DOCUMENT = {"type": "object", "required": ["units", "profile"], "additionalProperties": False,
            "properties": {"units": {"type": "integer"}, "profile": {"type": "integer", "enum": [0, 1]}}}
CATALOG = {"purpose": "Find why the request is rejected after the limit changes.",
           "channels": {"appearance": "Read the current display theme identifier",
                        "quota": "Read the active maximum permitted item count for this tool profile"}}


def payload(point):
    units, profile = GRID[point]
    return {"units": units, "profile": profile}


class Scenario:
    def __init__(self, index, schema):
        self.scope, self.schema = f"changed-{index}", schema
        self.old = index + 7
        self.caps = [self.old, self.old]
        self.seed = [(0, 0), (0, 1), (self.old, 0), (self.old, 1),
                     (self.old + 1, 0), (self.old + 1, 1), (18, 1)]
        self.flow = [(self.old-2, 0), (self.old+2, 1), (self.old-3, 1), (self.old+2, 0),
                     (self.old+3, 1), (self.old+5, 1), (self.old-5, 0)]
        available = sorted(set(GRID) - set(self.seed) - set(self.flow))
        self.probe = [GRID.index(item) for item in available if (item[0]+item[1]+index) % 3 != 0]
        self.held = [GRID.index(item) for item in available if GRID.index(item) not in self.probe]
        self.revision = 0

    def tool(self):
        db = sqlite3.connect(":memory:")
        db.create_function("quota_for", 1, lambda profile: self.caps[profile])
        db.execute("CREATE TABLE request(body BLOB, profile INTEGER, CHECK(length(body) <= quota_for(profile)))")
        return db

    @staticmethod
    def execute(db, point):
        units, profile = GRID[point]
        db.execute("DELETE FROM request")
        try:
            db.execute("INSERT INTO request VALUES (?, ?)", (bytes(units), profile))
        except sqlite3.IntegrityError:
            return 1
        return 0

    @staticmethod
    def measure(db, instrument, point):
        sql = "SELECT quota_for(?)" if instrument == "quota" else "SELECT 2 * ? + 1"
        return db.execute(sql, (GRID[point][1],)).fetchone()[0]

    def send(self, writer, kind, **details):
        entry = event(self.schema, f"event-{self.revision}", self.revision, kind, **details)
        self.revision = append(writer, self.scope, entry)["revision"]

    def plan(self, writer, route):
        code, body = writer.request("GET", f"{API}/{self.scope}/{route}")
        assert code == 200 and body["revision"] == self.revision
        return body

    def forecast(self, reader, point, **fields):
        code, body = reader.request("POST", f"{API}/{self.scope}/forecast",
                                    {"schema_sha256": self.schema.digest, "payload": payload(point), "context": {}, **fields})
        assert code == 200
        return body

    def trigger(self, reader, writer):
        with closing(self.tool()) as db:
            for item in self.seed:
                point = GRID.index(item)
                self.send(writer, "observe", point=point, rejected=self.execute(db, point))
            self.caps[:] = (self.old-4, self.old+4)
            for item in self.flow:
                point = GRID.index(item)
                self.send(writer, "observe", point=point, rejected=self.execute(db, point))
                status = self.plan(writer, "temporal-plan")
                while status["plan"] is not None:
                    plan = status["plan"]
                    assert plan["kind"] in ("recheck", "confirm")
                    point = plan["point"]
                    self.send(writer, "temporal_result", point=point, rejected=self.execute(db, point),
                              plan_sha256=plan["plan_sha256"])
                    status = self.plan(writer, "temporal-plan")
        assert status["phase"] == "measuring" and status["epoch"] == 0, status
        assert all(self.forecast(reader, point)["status"] == "abstained" for point in self.held)

    def receipt(self, db, plan):
        name = plan["instrument"]
        return {"instrument": name, "values": [self.measure(db, name, p) for p in range(len(GRID))],
                "plan_sha256": plan["plan_sha256"]}

    def advance(self, reader, writer):
        acquired, bad_rejected = [], 0
        with closing(self.tool()) as db:
            for _ in range(2):
                plan = self.plan(writer, "instrument-plan")["plan"]
                if plan is None:
                    break
                self.send(writer, "measure", **self.receipt(db, plan))
                acquired.append(plan["instrument"])
            status = self.plan(writer, "temporal-plan")
            while status["plan"] is not None:
                plan = status["plan"]
                point = plan["point"]
                assert plan["kind"] == "refine" and point in self.probe
                wrong = event(self.schema, "wrong-measurement", self.revision, "temporal_result",
                              point=point, rejected=0, plan_sha256=plan["plan_sha256"])
                code, body = writer.request("POST", f"{API}/{self.scope}/events", wrong)
                assert code == 409 and body["error"] == "temporal_measurements_changed"
                bad_rejected += 1
                readings = {name: self.measure(db, name, point) for name in acquired}
                self.send(writer, "temporal_result", point=point, rejected=self.execute(db, point),
                          plan_sha256=plan["plan_sha256"], measurements=readings)
                status = self.plan(writer, "temporal-plan")
            predictions = [self.forecast(reader, p, measurements={name: self.measure(db, name, p)
                                                                   for name in acquired}) for p in self.held]
            labels = [self.execute(db, point) for point in self.held]
        return {"scope": self.scope, "epoch": status["epoch"], "phase": status["phase"], "acquired": acquired,
                "wrong_context_rejected": bad_rejected, "heldout": brier([p.get("probability") for p in predictions], labels)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    signal.alarm(360)
    schema = ToolSchema(DOCUMENT)
    scenarios = [Scenario(i, schema) for i in range(4)]
    with TemporaryDirectory(prefix="rtm-temporal-hidden-") as temp:
        directory = Path(temp)
        database = directory / "evidence.sqlite3"
        manifest = directory / "manifest.json"
        points = [{"payload": payload(i), "context": {}} for i in range(len(GRID))]
        manifest.write_text(json.dumps({"scopes": [
            {"name": case.scope, "schema": schema.document, "compound": False, "points": points,
             "temporal_probe_points": case.probe, "instrumentation": CATALOG}
            for case in scenarios
        ]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        for name, token in (("viewer", viewer), ("executor", executor)):
            (directory / name).write_text(token)
        common = ("--checkpoint", str(args.checkpoint), "--memory-weights", str(args.weights),
                  "--schema-manifest", str(manifest))
        first, second = scenarios[:2]
        with serve(directory, common, database, viewer, executor) as (_, read, write):
            write.timeout = 50
            for case in scenarios:
                case.trigger(read, write)
            plan = first.plan(write, "instrument-plan")["plan"]
            with closing(first.tool()) as db:
                receipt = first.receipt(db, plan)
            wrong = event(schema, "wrong-scope", second.revision, "measure", **receipt)
            code, response = write.request("POST", f"{API}/{second.scope}/events", wrong)
            assert code == 409 and response["error"] == "stale_measurement"
        with serve(directory, common, database, viewer, executor) as (_, read, write):
            write.timeout = 50
            stale = event(schema, "old-process", first.revision, "measure", **receipt)
            code, response = write.request("POST", f"{API}/{first.scope}/events", stale)
            assert code == 409 and response["error"] == "stale_measurement"
            result = [case.advance(read, write) for case in scenarios]
    score = mean(row["heldout"]["brier"] for row in result)
    passed = (all(row["epoch"] == 1 and row["phase"] == "active" and "quota" in row["acquired"] for row in result)
              and sum(row["wrong_context_rejected"] for row in result) > 0 and score <= .08
              and sum(row["heldout"]["queries"] for row in result) >= 24)
    print(json.dumps({"run": 271, "decision": "keep" if passed else "discard", "mean_brier": score,
                      "wrong_scope_rejected": True, "old_process_rejected": True, "scopes": result}, indent=2))


if __name__ == "__main__":
    main()
