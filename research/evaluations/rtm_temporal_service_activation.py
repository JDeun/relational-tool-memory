"""Exercise server-owned temporal epochs with a real Qwen reader and SQLite tools."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import secrets
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve
from rtm_service.ledger import Ledger
from rtm_temporal_product import open_tool
from rtm_temporal_confirmation import execute
from rtm_unlogged_conditions import brier


WORLD_CAPS = ((15, 24), (17, 8), (19, 30), (21, 12))
COUNT = 48
DOCUMENT = {
    "type": "object", "required": ["dispatch"], "additionalProperties": False,
    "properties": {"dispatch": {"type": "object", "required": ["units"], "additionalProperties": False,
                                "properties": {"units": {"type": "integer", "minimum": 0, "maximum": 100}}}},
}


def payload(value):
    return {"dispatch": {"units": value}}


def read_forecasts(client, scope, schema, points):
    values = []
    for point in points:
        status, body = client.request("POST", f"{API}/{scope}/forecast",
                                      {"schema_sha256": schema.digest, "payload": payload(point), "context": {}})
        assert status == 200
        values.append(body)
    return values


class World:
    def __init__(self, name, index, old, new, kind):
        self.name, self.old, self.new, self.kind = name, old, new, kind
        self.seed = (0, old, old + 1, COUNT - 1)
        self.flow = (1, 44, old - 2, old + 2, old - 3, old + 3, 3, 42, 4, 41, 5, 40, 6, 39, 7, 38, 45)
        rem = sorted(set(range(COUNT)) - set(self.seed) - set(self.flow))
        self.allowed = [point for point in rem if (point + index) % 3 != 0]
        self.held = sorted(set(rem) - set(self.allowed))
        self.tool_state = {"cap": old, "forbidden": -1}
        self.cursor, self.revision = 0, 0
        self.steps = {"recheck": 0, "confirm": 0, "refine": 0}
        self.proof = None
        self.baseline = None

    def _send(self, writer, schema, kind, **values):
        record = event(schema, f"execution-{self.revision}", self.revision, kind, **values)
        self.revision = append(writer, self.name, record)["revision"]
        return record

    def status(self, writer):
        code, result = writer.request("GET", f"{API}/{self.name}/temporal-plan")
        assert code == 200 and result["revision"] == self.revision
        return result

    def bootstrap(self, reader, writer, schema):
        with closing(open_tool(self.tool_state)) as tool:
            for point in self.seed:
                self._send(writer, schema, "observe", point=point, rejected=execute(tool, point))
        self.baseline = read_forecasts(reader, self.name, schema, self.held)

    def drive(self, reader, writer, schema, *, stop_at_gap=False):
        with closing(open_tool(self.tool_state)) as tool:
            while self.cursor < len(self.flow):
                tick = self.cursor
                cap = self.new if self.kind != "stable" else self.old
                if tick >= 8 and self.kind == "burst":
                    cap = self.old
                elif tick >= 8 and self.kind == "mixed":
                    cap = self.old - 3
                self.tool_state["cap"] = cap
                point = self.flow[tick]
                self._send(writer, schema, "observe", point=point, rejected=execute(tool, point))
                self.cursor += 1
                status = self.status(writer)
                while status["plan"] is not None:
                    plan = status["plan"]
                    kind, planned_point = plan["kind"], plan["point"]
                    assert planned_point not in self.held
                    if kind == "refine":
                        assert planned_point in self.allowed
                    actual = execute(tool, planned_point)
                    entry = self._send(writer, schema, "temporal_result", point=planned_point, rejected=actual,
                                       plan_sha256=plan["plan_sha256"])
                    if kind == "confirm":
                        self.proof = entry
                    if sum(self.steps.values()) == 0:
                        assert append(writer, self.name, entry, expected=200)["replayed"]
                        replay = {**entry, "event_id": "stale-duplicate"}
                        assert writer.request("POST", f"{API}/{self.name}/events", replay)[0] == 409
                    self.steps[kind] += 1
                    status = self.status(writer)
                if status["phase"] != "active":
                    assert all(row["status"] == "abstained" for row in read_forecasts(reader, self.name, schema,
                                                                                     self.held[:1]))
                if status["phase"] == "unresolved" or (stop_at_gap and status["phase"] == "cooling"):
                    return

    def evaluate(self, reader, writer, schema):
        result = self.status(writer)
        candidate = read_forecasts(reader, self.name, schema, self.held)
        with closing(open_tool(self.tool_state)) as tool:
            observed = [execute(tool, point) for point in self.held]
        calibrated = brier([row.get("probability") for row in candidate], observed)
        baseline = brier([row.get("probability") for row in self.baseline], observed)
        corrected = None
        if result["epoch"] == 1:
            original = self.proof["rejected"]
            self._send(writer, schema, "correct", target=self.proof["event_id"], rejected=1-original)
            invalidated = self.status(writer)["phase"] == "invalidated"
            withheld = all(row["status"] == "abstained" for row in read_forecasts(reader, self.name, schema, self.held))
            self._send(writer, schema, "correct", target=self.proof["event_id"], rejected=original)
            restored = read_forecasts(reader, self.name, schema, self.held)
            corrected = invalidated and withheld and [r.get("probability") for r in restored] == [
                r.get("probability") for r in candidate]
        return {"scope": self.name, "kind": self.kind, "epoch": result["epoch"], "phase": result["phase"],
                "tool_checks": self.steps, "baseline": baseline, "candidate": calibrated,
                "correction_restored": corrected}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(420)
    start = monotonic()
    schema = ToolSchema(DOCUMENT)
    worlds = [World(f"{kind}-{i}", i, *caps, kind) for kind in ("shift", "burst", "stable")
              for i, caps in enumerate(WORLD_CAPS)]
    worlds.append(World("mixed", 0, 20, 10, "mixed"))
    with TemporaryDirectory(prefix="rtm-temporal-live-") as temp:
        directory = Path(temp)
        database = directory / "active.sqlite3"
        manifest = directory / "manifest.json"
        points = [{"payload": payload(point), "context": {}} for point in range(COUNT)]
        manifest.write_text(json.dumps({"scopes": [
            {"name": world.name, "schema": schema.document, "compound": False, "points": points,
             "temporal_probe_points": world.allowed} for world in worlds
        ]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        for name, token in (("viewer", viewer), ("executor", executor)):
            (directory / name).write_text(token)
        common = ("--checkpoint", str(args.checkpoint), "--memory-weights", str(args.weights),
                  "--schema-manifest", str(manifest))
        first = worlds[0]
        with serve(directory, common, database, viewer, executor) as (process, read, write):
            assert read.request("GET", f"{API}/{first.name}/temporal-plan")[0] == 401
            for world in worlds:
                world.bootstrap(read, write, schema)
            first.drive(read, write, schema, stop_at_gap=True)
            frozen = first.status(write)
            assert frozen["phase"] == "cooling"
            process.kill()
            process.wait(timeout=30)
        with serve(directory, common, database, viewer, executor) as (_, read, write):
            resumed = first.status(write) == frozen
            for world in worlds:
                world.drive(read, write, schema)
            rows = [world.evaluate(read, write, schema) for world in worlds]
            snapshots = {world.name: Ledger(database).get(world.name) for world in worlds}
        command = [sys.executable, "-m", "rtm_service", "audit-schema", *common, "--db", str(database)]
        audit = json.loads(subprocess.check_output(command, cwd=Path.cwd(), text=True, timeout=90))
        audit_exact = all(audit[world.name] == snapshots[world.name][0] == world.revision for world in worlds)
    shifts = [row for row in rows if row["kind"] == "shift"]
    safe = all(row["epoch"] == 0 and row["phase"] == "active" and row["tool_checks"]["refine"] == 0
               for row in rows if row["kind"] in ("burst", "stable"))
    mixed = rows[-1]
    gain = sum(row["baseline"]["brier"] - row["candidate"]["brier"] for row in shifts) / len(shifts)
    passed = (all(row["epoch"] == 1 and row["candidate"]["brier"] <= .08
                  and row["tool_checks"]["refine"] <= 4 and row["correction_restored"] for row in shifts)
              and gain >= .10 and safe and mixed["phase"] == "unresolved" and mixed["candidate"]["covered"] == 0
              and resumed and audit_exact)
    print(json.dumps({"run": 266, "decision": "keep" if passed else "discard", "seconds": monotonic()-start,
                      "mean_brier_gain": gain, "safe_controlled_scopes": safe, "recovered_during_cooling": resumed,
                      "audit_exact": audit_exact, "scope_results": rows}, indent=2))


if __name__ == "__main__":
    main()
