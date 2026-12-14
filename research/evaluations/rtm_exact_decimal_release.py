"""Verify exact fixed-point measurements through the durable HTTP product."""

import argparse
from contextlib import ExitStack
from decimal import Decimal
import json
from itertools import product
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from time import monotonic

from rtm_bounded_forecast_product import train
from rtm_cross_host_schema_recovery import audit, backup, create_tokens
from rtm_decimal_measurement_trial import VALUES, http_payload, http_tool, mcp_payload, mcp_tool
from rtm_minimum_scope_recovery import refused
from rtm_model.tool_schema import ToolSchema
from rtm_schema_release import API, append, event, serve
from rtm_service.decimal_json import canonical_decimal_json
from test_rtm_service import Client


PATHS = {"openapi": [["amount"], ["limit"]], "mcp": [["meter", "used"], ["meter", "ceiling"]]}
REFERENCE = "b"*64


def declaration(name, schema, rows, payload, paths):
    groups = [{"unit": "meter", "places": 2, "paths": paths}]
    scope = {"name": name, "schema": schema.document, "compound": False, "bounded_forecast": True,
             "decimal_measurements": groups, "points": [{"payload": payload(*row), "context": {}} for row in rows]}
    return scope, ToolSchema(schema.document, decimal_groups=groups)


def roles(directory):
    viewer, executor = create_tokens(directory)
    predictor, observer = (secrets.token_hex(24) for _ in range(2))
    (directory / "pseudonym.key").write_bytes(secrets.token_bytes(32))
    for name, token in (("predictor", predictor), ("observer", observer)):
        (directory / name).write_text(token)
    config = {"capture": {"capture": "a"*64, "reference_sha256": REFERENCE, "release_commit": "c"*40,
                          "source_kind": "fixture", "scopes": ["precision"], "timeout_ms": 30_000},
              "database": "shadow.sqlite3", "key_file": "pseudonym.key", "prediction_token_file": "predictor",
              "outcome_token_file": "observer"}
    (directory / "shadow.json").write_text(json.dumps(config))
    return viewer, executor, predictor


def forecast(reader, name, schema, payload):
    status, answer = reader.request("POST", f"{API}/{name}/forecast",
                                    {"payload": payload, "context": {}, "schema_sha256": schema.digest})
    assert status == 200, (status, answer)
    return answer


def read_scope(reader, name, schema, payload, cases):
    return [forecast(reader, name, schema, payload(*row)) for row in cases]


def exercise(reader, writer, procedures, approved, held):
    verified, examples, revisions = {}, {}, {}
    for name, (schema, definition, execute, payload) in procedures.items():
        revision, (index, outcome), count = train(reader, writer, name, schema, definition["points"], approved, execute)
        before = read_scope(reader, name, schema, payload, held)
        observed = [execute(payload(*row)) for row in held]
        assert count > 0 and all(answer["status"] == "predicted" and int(answer["probability"] >= .5) == truth
                                 for answer, truth in zip(before, observed, strict=True))
        contradicted = append(writer, name, event(schema, "wrong-decimal", revision, "observe", point=index,
                                                  rejected=1-outcome))["revision"]
        assert read_scope(reader, name, schema, payload, held) == [{"status": "abstained", "revision": contradicted}]*12
        current = append(writer, name, event(schema, "withdraw-wrong-decimal", contradicted, "retract",
                                            target="wrong-decimal"))["revision"]
        restored = read_scope(reader, name, schema, payload, held)
        assert restored == [{**answer, "revision": current} for answer in before]
        verified[name] = {"interventions": count, "correct": len(observed), "contradiction_withheld": True}
        examples[name], revisions[name] = restored, current
    return verified, examples, revisions


def precision_controls(reader, writer, schema, ordinary):
    for index, outcome in ((0, 0), (1, 1)):
        append(writer, "precision", event(schema, f"ingress-{index}", index, "observe", point=index, rejected=outcome))
    template = '{{"payload":{},"context":{{}},"schema_sha256":"'+schema.digest+'"}}'
    first = reader.request("POST", f"{API}/precision/forecast", raw=template.format("0.01"))[1]
    maximum = reader.request("POST", f"{API}/precision/forecast", raw=template.format("90071992547409.91"))[1]
    assert first["status"] == maximum["status"] == "predicted" and first["probability"] < .5 < maximum["probability"]
    for bad in ("0.010000000000000000001", "90071992547409.92", "1e1000000", "true"):
        status, answer = reader.request("POST", f"{API}/precision/forecast", raw=template.format(bad))
        assert status == 422 and answer["error"] == "invalid_measurement"
    reply = forecast(reader, "ordinary", ordinary, 1)
    assert reply == {"status": "abstained", "revision": 0}
    assert reader.request("POST", f"{API}/ordinary/forecast", raw=template.format("0.01"))[0] == 400
    return template


def shadow_cases(client, template, before=None):
    event_id = "f"*64

    def request(literal):
        return (f'{{"event":"{event_id}","reference_sha256":"{REFERENCE}","reference_ppm":500000,"forecast":'
                +template.format(literal)+"}")
    route = f"{API}/precision/shadow-forecast"
    first_status, first = client.request("POST", route, raw=request("0.01"))
    if before is not None:
        assert first == {**before, "replayed": True}
    assert first_status == 200 and first["status"] == "predicted"
    replay = client.request("POST", route, raw=request("1.000e-2"))
    assert replay == (200, {**first, "replayed": True})
    bad = client.request("POST", route, raw=request("0.010000000000000000001"))
    assert bad[0] == 409 and bad[1]["error"] == "shadow_event_conflict"
    return first


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    started = monotonic()
    with ExitStack() as resources:
        directory = args.directory = Path(resources.enter_context(TemporaryDirectory(prefix="rtm-decimal-product-")))
        database, saved = directory / "live.sqlite3", directory / "backup.sqlite3"
        transports = {"openapi": (resources.enter_context(http_tool()), http_payload),
                      "mcp": (resources.enter_context(mcp_tool()), mcp_payload)}
        combinations = tuple(product(range(6), range(6), (False, True)))
        held = [row for row in combinations if row[0] != row[1] and row[1] != 2 and (row[0]+2*row[1]) % 4 == 1]
        approved = [row for row in combinations if row not in held]
        procedures, definitions = {}, []
        for name, ((schema, execute, _), raw_payload) in transports.items():
            def payload(a, b, mode, _marker=None, build=raw_payload):
                return build(VALUES[a], VALUES[b], mode)
            definition, exact_schema = declaration(name, schema, approved, payload, PATHS[name])
            definitions.append(definition)
            procedures[name] = (exact_schema, definition, execute, payload)
        numeric = ToolSchema({"type": "number"})
        precision, exact_precision = declaration("precision", numeric, [(Decimal("0.01"),), (Decimal("90071992547409.91"),)],
                                                  lambda value: value, [[]])
        definitions += [precision, {"name": "ordinary", "schema": numeric.document, "compound": False,
                                    "points": [{"payload": 1, "context": {}}]}]
        manifest = directory / "manifest.json"
        manifest.write_text(canonical_decimal_json({"scopes": definitions}))
        viewer, executor, predictor = roles(directory)
        options = ("--checkpoint", args.checkpoint, "--schema-manifest", manifest, "--memory-weights", args.weights,
                   "--shadow-config", directory / "shadow.json")
        with serve(directory, options, database, viewer, executor) as (process, reader, writer):
            verified, examples, revisions = exercise(reader, writer, procedures, approved, held)
            template = precision_controls(reader, writer, exact_precision, numeric)
            initial_shadow = shadow_cases(Client(reader.port, predictor), template)
            backup(database, saved)
            process.kill()
            assert process.wait(timeout=20) != 0
        with serve(directory, options, saved, viewer, executor) as (_, reader, _):
            for name, (schema, _, _, payload) in procedures.items():
                assert read_scope(reader, name, schema, payload, held) == examples[name]
            shadow_cases(Client(reader.port, predictor), template, initial_shadow)
        actual = audit(saved, args)
        assert actual == {**revisions, "precision": 2, "ordinary": 0}
        incompatible = directory / "incompatible.json"
        definitions[0]["decimal_measurements"][0]["unit"] = "different-meter"
        incompatible.write_text(canonical_decimal_json({"scopes": definitions}))
        refused(directory, (*options[:3], incompatible, *options[4:]), saved, (viewer, executor), "different initial schema")
    print(json.dumps({"run": 310, "decision": "keep", "seconds": monotonic()-started, "tools": verified,
                      "wire_precision_controls_passed": True, "shadow_exact_replay": True, "policy_rebind_rejected": True,
                      "restart_cases": 24, "ledger_audit": actual, "approved_customer_cases": 0}, indent=2))


if __name__ == "__main__":
    main()
