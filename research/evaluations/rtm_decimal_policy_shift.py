"""Exercise temporal discovery on decimal inputs through actual tool transports."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_bounded_temporal_holdout import UnseenScope
from rtm_cross_host_schema_recovery import audit, create_tokens
from rtm_decimal_measurement_trial import http_payload, http_tool, mcp_payload, mcp_tool
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import serve


GROUP = [{"unit": "meter", "places": 2, "paths": [["units"]]}]
SCHEMA = {"type": "object", "required": ["units"], "additionalProperties": False,
          "properties": {"units": {"type": "number"}}}


@contextmanager
def delegated_transport(factory, payload, cap_file, *, strict):
    """Forward a caller's raw measurement with a separately controlled tool limit."""
    with factory() as (_declared, execute, protocol):
        def preview(request):
            cap_minor_units = int(cap_file.read_text())+int(strict)
            return execute(payload(request["units"], cap_minor_units/100, False))

        yield ToolSchema(SCHEMA, decimal_groups=GROUP), preview, protocol


def http_preview(cap_file):
    return delegated_transport(http_tool, http_payload, cap_file, strict=False)


def mcp_preview(cap_file):
    return delegated_transport(mcp_tool, mcp_payload, cap_file, strict=True)


def amount(minor_units):
    return {"units": minor_units/100}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    with TemporaryDirectory(prefix="rtm-decimal-shift-") as root:
        directory = args.directory = Path(root)
        scopes = [UnseenScope("meter-http", 0, http_preview, amount, (20, 30, 12), directory),
                  UnseenScope("meter-mcp", 1, mcp_preview, amount, (24, 14, 34), directory)]
        manifest, database = directory / "manifest.json", directory / "rtm.sqlite3"
        manifest.write_text(json.dumps({"scopes": [{**scope.definition(), "decimal_measurements": GROUP} for scope in scopes]}))
        credentials = create_tokens(directory)
        options = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights)
        with serve(directory, options, database, *credentials) as (process, reader, writer):
            stages = [stage for scope in scopes for stage in scope.run(reader, writer)]
            before = [scope.responses(reader, scope.queries(2)) for scope in scopes]
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, options, database, *credentials) as (_, reader, writer):
            assert before == [scope.responses(reader, scope.queries(2)) for scope in scopes]
            assert all(scope.status(writer)["epoch"] == 2 for scope in scopes)
        audited = audit(database, args)
        assert audited == {scope.name: scope.revision for scope in scopes}
    passed = (all(stage["epoch"] == stage["expected_epoch"] and stage["phase"] == "active"
                  and stage["unseen"]["covered"] >= 7 and stage["unseen_wrong"] == 0
                  and stage["uncertain_boundary_withheld"] and stage["investigation_withheld"] for stage in stages)
              and sum(stage["transport_failure_recovered"] for stage in stages) == 2
              and sum(stage["previous_plan_rejected"] for stage in stages) == 2)
    print(json.dumps({"run": 317, "decision": "keep" if passed else "discard", "seconds": monotonic()-started,
                      "stages": stages, "force_restart_replayed": sum(map(len, before)), "ledger_audit": audited,
                      "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
