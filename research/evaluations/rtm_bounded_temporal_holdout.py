"""Check new bounded measurements under real tool-policy changes."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_schema_release import API, serve
from rtm_temporal_tool_transports import COUNT, Scope, http_tool, mcp_tool
from rtm_unlogged_conditions import brier


@contextmanager
def scaled(factory, cap_file):
    expanded = cap_file.with_suffix(".expanded")
    expanded.write_text(str(2*int(cap_file.read_text())))
    with factory(expanded) as transport:
        yield transport


class UnseenScope(Scope):
    def __init__(self, name, index, factory, payload, caps, folder):
        super().__init__(name, index, lambda file: scaled(factory, file), lambda n: payload(2*n), caps, folder)
        self.payload = payload
        self.reader = None
        self.checked_investigation = False

    def definition(self):
        return {"name": self.name, "schema": self.schema.document, "compound": False, "bounded_forecast": True,
                "points": [{"payload": self.make(point), "context": {}} for point in range(COUNT)],
                "temporal_probe_points": self.refine}

    def queries(self, epoch):
        cap = self.caps[epoch]*2
        return (3, 7, 17, cap-5, cap-3, cap+1, cap+5, cap+7, 81, 91)

    def responses(self, reader, queries):
        rows = []
        for units in queries:
            data = {"schema_sha256": self.schema.digest, "payload": self.payload(units), "context": {}}
            status, result = reader.request("POST", f"{API}/{self.name}/forecast", data)
            assert status == 200 and result["revision"] == self.revision
            rows.append(result.get("probability"))
        return rows

    def status(self, writer):
        state = super().status(writer)
        if state["phase"] != "active" and not self.checked_investigation:
            assert self.responses(self.reader, self.queries(state["epoch"]+1)) == [None]*10
            self.checked_investigation = True
        return state

    def advance(self, reader, writer, epoch):
        self.reader = reader
        self.checked_investigation = False
        queries = self.queries(epoch)
        if epoch == 1:
            assert self.responses(reader, queries) == [None]*10
        row = super().advance(reader, writer, epoch)
        probabilities = self.responses(reader, queries)
        with self.factory(self.cap_file) as (_, invoke, _):
            observed = [invoke(self.payload(units)) for units in queries]
        mistakes = sum(value is not None and int(value >= .5) != outcome
                       for value, outcome in zip(probabilities, observed, strict=True))
        return {**row, "unseen": brier(probabilities, observed), "unseen_wrong": mistakes,
                "uncertain_boundary_withheld": probabilities[5] is None,
                "investigation_withheld": self.checked_investigation}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    with TemporaryDirectory(prefix="rtm-bounded-temporal-") as root:
        directory = Path(root)
        scopes = [
            UnseenScope("dispatch", 0, http_tool, lambda n: {"dispatch": {"units": n}}, (20, 30, 12), directory),
            UnseenScope("parcel", 1, mcp_tool, lambda n: {"request": {"parcel": {"count": n}}}, (24, 14, 34), directory),
        ]
        manifest, database = directory / "manifest.json", directory / "rtm.sqlite3"
        manifest.write_text(json.dumps({"scopes": [scope.definition() for scope in scopes]}))
        viewer, executor = secrets.token_hex(24), secrets.token_hex(24)
        for name, token in (("viewer", viewer), ("executor", executor)):
            (directory / name).write_text(token)
        options = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights)
        with serve(directory, options, database, viewer, executor) as (process, reader, writer):
            stages = [stage for scope in scopes for stage in scope.run(reader, writer)]
            before = [scope.responses(reader, scope.queries(2)) for scope in scopes]
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, options, database, viewer, executor) as (_, reader, writer):
            after = [scope.responses(reader, scope.queries(2)) for scope in scopes]
            assert before == after
            assert all(scope.status(writer)["epoch"] == 2 for scope in scopes)
        command = (sys.executable, "-m", "rtm_service", "audit-schema", "--db", database, *options)
        audited = json.loads(subprocess.check_output(command, timeout=90))
        assert audited == {scope.name: scope.revision for scope in scopes}
    passed = (all(stage["epoch"] == stage["expected_epoch"] and stage["phase"] == "active"
                  and stage["unseen"]["covered"] >= 7 and stage["unseen_wrong"] == 0
                  and stage["uncertain_boundary_withheld"] and stage["investigation_withheld"] for stage in stages)
              and sum(stage["transport_failure_recovered"] for stage in stages) == 2
              and sum(stage["previous_plan_rejected"] for stage in stages) == 2)
    print(json.dumps({"run": 298, "decision": "keep" if passed else "discard", "seconds": monotonic()-started,
                      "stages": stages, "force_restart_replayed": sum(map(len, before)), "ledger_audit": audited,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
